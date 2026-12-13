"""Freeze physical operator prices and replay real, independently observed scheduler trajectories."""

import argparse
import hashlib
import math
from collections import Counter, defaultdict
from functools import lru_cache
from graphlib import TopologicalSorter
from pathlib import Path
from statistics import mean, median

from srl.cost.graph.evidence import digest, read, save

from .compiled_inference import rank_plan, structures
from .compiled_model import CompiledInference
from .compiled_model import distance as route_distance
from .compiler_window import WindowReader, read_trace
from .replay_pricing import apply_replay, replay_keys
from .replica_steps import dispatch_key, joint_step, rank_features, report_rounds, withhold_partial_total, world_size
from .submission_cadence import ENGINE_STATES, SubmissionHistory, calibrate, price_state, rank_binding
from .workload_experts import bind_layer, compatible_routes, index_routes, local_load, nearest_price
from .workload_experts import validate as validate_routes
from .workload_layout import RankLayout, StepLayout


def features(step):
    if "ranks" in step:
        return StepLayout.from_step(step).features
    return RankLayout.from_step(step).features()


def bucket(x):
    return dispatch_key(x)


def inventory(root):
    data = read(root / "workload.json")
    if data["schema"] != "workload.capture.v1" or not data["calls"]:
        raise ValueError("Incomplete real workload capture.")
    return data


def trajectory(folder, domain):
    size = world_size(domain) if isinstance(domain, dict) else domain
    ranks = [read(folder / f"steps-rank{r}.json") for r in range(size)]
    if isinstance(domain, dict) and domain.get("dp", 1) > 1:
        sequence = [str(n) for n in range(len(ranks[0]))]
        if not sequence or any(set(v) != set(sequence) for v in ranks):
            raise ValueError("Missing global EP participant or forward round.")
        return {bid: joint_step([v[bid] for v in ranks], domain) for bid in sequence}
    if not ranks[0] or any(v != ranks[0] for v in ranks[1:]):
        raise ValueError("TP participants disagree on scheduler steps or dispatch.")
    return ranks[0]


def input_ids(data):
    return {r["prompt_digest"] for c in data["calls"] for r in c["requests"]}


def axes(kind, x, rank=0):
    _, _, padded, n, actual, kv, extent = rank_features(x, rank)
    if kind in ("comm", "comm-logits") and len(x) > 7:
        return tuple(x[i+2] for i in range(7,len(x),7))
    if kind == "attention":
        return (padded, actual, kv, extent)
    if kind == "logits":
        return (n,)
    if kind == "comm-logits":
        return (n,)
    return (padded,)


def implementation(packet, definitions):
    owner = packet["owner"]
    # Keep the launch variant (including block shape), group and rank. Grid size
    # varies with tensor volume and belongs on a pricing axis.
    signatures = [[s[0], s[1], s[3] if s[0] == "kernel" else None] for s in packet["signatures"]]
    ops = definitions.get(owner, {}).get("operators", [])
    if owner.startswith("runner/") and owner != "runner/graph_output_copy":
        kind = "comm-logits" if packet["channel"] else "logits"
    elif packet["channel"]:
        kind = "comm"
    elif any("attention" in op.lower() for _, op in ops) and any(
        word in str(signatures).lower()
        for word in ("attention", "flash", "fmha", "paged", "splitkv", "combine", "mla")
    ):
        kind = "attention"
    else:
        kind = "compute"
    return kind, [owner, signatures, packet["channel"] and [packet["channel"][0], packet["channel"][2]]]


def implementation_contract(graph, labels):
    """Ignore only the tiling of a named Triton launch at the same bound FX slot."""

    def signature(pid, scale):
        label = labels[pid]
        if len(label) < 7 or not label[3].startswith("fx/") or label[5] is not None:
            return pid, scale
        launches = []
        for (kind, name, block), volume in zip(label[4], scale, strict=True):
            if kind == "kernel" and name.startswith("triton_"):
                launches.append([kind, name])
            else:
                launches.append([kind, name, block, volume])
        return [*label[:4], launches, *label[5:]]

    nodes = [
        [parents, [signature(pid, scale) for pid, scale in prices]]
        for parents, prices in graph["nodes"]
    ]
    return digest(dict(graph, nodes=nodes))


def observe(root, consume, route_index=None):
    record = inventory(root)
    if not record["sampled"]:
        raise ValueError("A physical graph witness requires kernel samples.")
    tp = world_size(record["domain"])
    rejected = []
    defs = structures(root, list(range(tp)))
    groups = [read(root / f"groups-rank{r}.json") for r in range(tp)]
    native = [read(root / f"native-rank{r}.json") for r in range(tp)]
    for call in record["calls"]:
        folder = root / call["folder"]
        input_digests = (
            [read(folder / f"sample-inputs-rank{r}.json") for r in range(tp)] if route_index is not None else []
        )
        for bid, step in trajectory(folder, record["domain"]).items():
            if not step["sample"]:
                continue
            x = features(step)
            plans = []
            for r in range(tp):
                trace = folder / f"sample-{bid}" / f"rank{r}.pt.trace.json.gz"
                try:
                    rows, _ = WindowReader(read_trace(trace)).window(int(bid), native[r], list(defs[r]))
                    plans.append(
                        rank_plan(rows, groups[r], defs[r], ep_backend=record["domain"].get("all2all_backend"))
                    )
                except ValueError as exc:
                    rejected.append(
                        dict(call=call["folder"], batch_id=bid, rank=r, dispatch=bucket(x), reason=str(exc))
                    )
                    break
            else:
                routes = None
                if route_index is not None:
                    prompts = tuple(r["prompt_digest"] for r in call["requests"])
                    matched = route_index.get((prompts, x, tuple(ids[bid] for ids in input_digests)), {})
                    if len(matched) != 1:
                        raise ValueError(f"Missing unique route calibration for the actual inputs of step {bid}.")
                    routes = next(iter(matched.values()))
                consume(x, plans, defs, routes)
    return rejected


def physical_graph(x, plans, defs, *, pricing=True, bind_slots=True, bind_submissions=False, routes=None):
    nodes = {}
    observations = defaultdict(list)
    labels = {}
    ends = []
    geometry = {}
    launch_kinds = []
    release_slots = {}
    for r, plan in enumerate(plans):
        slots = Counter()
        names = [f"r{r}/{i}" if p["channel"] is None else "c/" + str(p["channel"]) for i, p in enumerate(plan)]
        if bind_submissions:
            kinds, rank_slots = rank_binding(plan)
            launch_kinds.append(kinds)
            release_slots.update({(r, name): slot for name, slot in zip(names, rank_slots, strict=True)})
        ends.append(sorted(set(names) - {names[j] for p in plan for j in p["parents"]}))
        for i, p in enumerate(plan):
            key = names[i]
            kind, impl = implementation(p, defs[r])
            label = [r, rank_features(x,r)[0], kind, *impl]
            if bind_slots:
                # The same CUDA binary can serve different projections inside
                # one FX partition. Preserve their identities across input sizes.
                slot = (p["owner"], p["lane"])
                label.append([p["lane"], slots[slot]])
                slots[slot] += 1
            if routes:
                label.append(bind_layer(p, defs[r], routes[str(r)]))
            price = digest(label)[:24]
            labels[price] = label
            scale = tuple(math.prod(sig[2]) if sig[0] == "kernel" else int(sig[2]) for sig in p["signatures"])
            geometry[r, key] = scale
            if pricing:
                # Kineto increases host submission gaps. Only FULL replay-internal
                # gaps have a device-side origin independent of host instrumentation.
                gap = 0.0
                if rank_features(x,r)[0] == "FULL" and p["owner"].startswith("fx/") and p["parents"]:
                    gap = max(0, p["start"] - max(plan[j]["end"] for j in p["parents"]))
                observations[price, scale].append(p["busy"] + gap)
            node = nodes.setdefault(key, dict(parents=set(), prices=[], members=p["channel"] and p["channel"][0]))
            node["parents"].update(names[j] for j in p["parents"])
            node["prices"].append(price)
    for n in nodes.values():
        if n["members"] and sorted(labels[k][0] for k in n["prices"]) != sorted(n["members"]):
            raise ValueError("Incomplete collective participants.")
    order = list(TopologicalSorter({name: sorted(n["parents"]) for name, n in nodes.items()}).static_order())
    index = {name: i for i, name in enumerate(order)}
    graph = dict(
        nodes=[
            [
                sorted(index[p] for p in nodes[name]["parents"]),
                [[pid, geometry[labels[pid][0], name]] for pid in nodes[name]["prices"]],
            ]
            for name in order
        ],
        ends=[[index[name] for name in names] for names in ends],
    )
    if routes and len(x) > 7:
        transfers = {}
        seen = defaultdict(set)
        for name, node in nodes.items():
            if not node["members"]:
                continue
            quotes = [labels[k] for k in node["prices"]]
            operation = quotes[0][5][1]
            semantic, _, implementation_name = operation.partition("/")
            if semantic not in {"dispatch", "combine"}:
                continue
            layers = {v[-1] for v in quotes}
            if len(layers) != 1 or None in layers:
                raise ValueError("EP partners disagree on the routed layer for a transfer.")
            (layer,) = layers
            seen[layer].add(semantic)
            transfers[str(index[name])] = dict(
                layer=layer, stage=semantic, members=node["members"], implementation=implementation_name
            )
        if any(seen[layer] != {"dispatch", "combine"} for layer in next(iter(routes.values()))):
            raise ValueError("Incomplete dispatch/combine coverage for a distributed expert layer.")
        graph["expert_transfers"] = transfers
    if bind_submissions:
        graph["launch_kinds"] = launch_kinds
        graph["release_slots"] = [
            [release_slots[labels[pid][0], name] for pid in nodes[name]["prices"]] for name in order
        ]
    return graph, labels, observations


def joint_observations(graph, observed):
    """Use one service measurement per rendezvous before pooling independent snapshots."""
    for _, cells in graph["nodes"]:
        if len(cells) < 2:
            continue
        keys = [(pid, tuple(scale)) for pid, scale in cells]
        if any(len(observed[k]) != 1 for k in keys):
            raise ValueError("Collective calibration needs unambiguous physical slots.")
        service = min(observed[k][0] for k in keys)
        for k in keys:
            observed[k] = [service]


def collect_graphs(roots, price_samples=None, *, bind_slots=True, bind_submissions=False, route_index=None):
    graphs, variants, labels = {}, defaultdict(list), {}

    profiles, routed_prices, scenarios = {}, defaultdict(list), defaultdict(list)

    def add(x, plans, defs, routes):
        graph, ids, observed = physical_graph(
            x,
            plans,
            defs,
            pricing=price_samples is not None,
            bind_slots=bind_slots,
            bind_submissions=bind_submissions,
            routes=routes,
        )
        key = digest(graph)
        graphs.setdefault(key, graph)
        variants[bucket(x)].append([list(x[4:]), key])
        labels.update(ids)
        if routes:
            profile = digest(routes)
            profiles[profile] = routes
            scenarios[bucket(x)].append([list(x[4:]), key, profile])
        if price_samples is not None:
            if bind_slots:
                joint_observations(graph, observed)
            for (pid, scale), vs in observed.items():
                feature = axes(ids[pid][2], x, ids[pid][0]) + scale
                price_samples[pid][feature].append(median(vs))
                if routes and ids[pid][-1]:
                    routed_prices[pid].append([feature, profile, median(vs)])

    rejected = []
    for root in roots:
        rejected.extend(dict(capture=root.name, **row) for row in observe(root, add, route_index))
    if not graphs and price_samples is not None:
        raise ValueError(f"No complete physical graph samples. First rejection: {rejected[:1]}")
    bank = dict(graphs=graphs, variants=dict(variants), labels=labels, rejected=rejected)
    if price_samples is not None and bind_slots:
        bank["collective_pricing"] = "joint_service"
    if route_index is not None:
        if not routed_prices:
            raise ValueError("No physical nodes bound to the observed expert layers.")
        bank["experts"] = dict(profiles=profiles, prices=dict(routed_prices), scenarios=dict(scenarios))
    return bank


def rank_times(folder, steps, tp):
    ranks = [read(folder / f"times-rank{r}.json") for r in range(tp)]
    if any(set(t) != set(steps) or any(v <= 0 or not math.isfinite(v) for v in t.values()) for t in ranks):
        raise ValueError("Incomplete rank-local reference times.")
    return ranks


def measured(folder, steps, tp):
    ranks = rank_times(folder, steps, tp)
    return {b: max(t[b] for t in ranks) for b in steps}


def freeze(kernel_roots, clean_root, submission_roots=(), route_roots=(), *, scope=()):
    if isinstance(kernel_roots, Path):
        kernel_roots = [kernel_roots]
    clean = inventory(clean_root)
    kernels = [inventory(root) for root in kernel_roots]
    if (
        not kernels
        or clean["sampled"]
        or clean.get("outer_trace") or clean.get("sampled_routes") or clean.get("submission_probe")
        or any(k["domain"] != clean["domain"] for k in kernels)
    ):
        raise ValueError("Clean calibration and kernel captures need the same deployment.")
    has_experts = any(r["has_experts"] for r in clean["domain"]["ranks"])
    if has_experts != bool(route_roots):
        raise ValueError("MoE workload pricing needs a separate per-layer routing calibration.")
    routes = index_routes(route_roots, clean["domain"]) if has_experts else None
    samples = defaultdict(lambda: defaultdict(list))
    bank = collect_graphs(kernel_roots, samples, bind_submissions=bool(submission_roots), route_index=routes)
    if scope:
        if set(bank["variants"]) != set(scope):
            raise ValueError("Requested calibration scope differs from the observed dispatch set.")
        bank["scope"] = sorted(set(scope))
    if clean["domain"].get("dp", 1) > 1:
        experts = bank["experts"]
        experts["traffic"] = {
            key: validate_routes(profile, clean["domain"]) for key, profile in experts["profiles"].items()
        }
    prices = {
        k: [[list(coord), median(values)] for coord, values in sorted(coords.items())] for k, coords in samples.items()
    }
    remainder = defaultdict(list)
    dispatches = defaultdict(set)
    for call in clean["calls"]:
        folder = clean_root / call["folder"]
        steps = trajectory(folder, clean["domain"])
        for step in steps.values():
            x = features(step)
            dispatches[f"{x[1]}/{x[3]}/{x[4]}"].add((x[0], x[2]))
        wall = read(folder / "wall.json")["elapsed_ms"]
        ref = measured(folder, steps, world_size(clean["domain"]))
        remainder[call["api"]].append([len(steps), wall - sum(ref.values())])
    overhead = {api: sum(re for _, re in rows) / sum(n for n, _ in rows) for api, rows in remainder.items()}
    body = dict(
        dispatches={k: sorted(v) for k, v in dispatches.items()},
        binding_version=2,
        domain=clean["domain"],
        bank=bank,
        prices=prices,
        calibration_prompts=sorted(
            input_ids(clean).union(*(input_ids(k) for k in kernels), *(input_ids(inventory(r)) for r in route_roots))
        ),
        outside_ms_per_step=overhead,
        wall_calibration=dict(remainder),
    )
    if submission_roots:
        submission = calibrate(submission_roots, bank, clean["domain"])
        body["submission"] = submission
        body["calibration_prompts"] = sorted(set(body["calibration_prompts"]).union(submission["prompts"]))
    artifact = dict(schema="workload.prices.v1", sha256=digest(body), body=body)
    if body.get("submission", {}).get("lifecycle") == "paired":
        from .submission_cadence import select_non_jit_samples

        body["submission"]["selection"] = select_non_jit_samples(WorkloadPrices(artifact), clean_root, clean)
        artifact["sha256"] = digest(body)
    return artifact


def distance(a, b):
    return sum(
        abs(math.log2(max(1, x) / max(1, y))) for x, y in zip(a, b, strict=True) if x is not None and y is not None
    )


class MissingPrice(ValueError):
    def __init__(self, *reasons, tasks=()):
        super().__init__(*reasons)
        self.tasks = tasks


class MissingGraph(MissingPrice):
    pass


class WorkloadPrices(CompiledInference):
    def __init__(self, artifact):
        if artifact["schema"] != "workload.prices.v1" or digest(artifact["body"]) != artifact["sha256"]:
            raise ValueError("Corrupt workload pricing artifact.")
        super().__init__(artifact["body"])

    def _build_runtime(self):
        self.bank = self.body["bank"]
        self.graphs = dict(self.bank["graphs"])
        self.graph_keys = {id(graph): key for key, graph in self.graphs.items()}
        self.labels = dict(self.bank["labels"])
        self.contract = lru_cache(maxsize=None)(lambda key: implementation_contract(self.graphs[key], self.labels))
        self.replay_keys = lru_cache(maxsize=None)(lambda key: replay_keys(self.graphs[key], self.labels))
        self.quote = lru_cache(maxsize=131072)(self._quote)
        self.shape_distance = lru_cache(maxsize=32768)(distance)
        self.empirical_quote = lru_cache(maxsize=131072)(self._empirical_quote)
        self.calibrated_load = lru_cache(maxsize=32768)(self._calibrated_load)

    def _calibrated_load(self, profile, layer, rank):
        return local_load(self.bank["experts"]["profiles"][profile], layer, rank, self.body["domain"])

    def _expert_quote(self, pid, coord, targets):
        """Resolve the shape once before comparing routes within the closest observations."""
        rank, layer = str(self.labels[pid][0]), self.labels[pid][-1]
        samples = self.bank["experts"]["prices"][pid]
        if not samples:
            raise MissingPrice(f"Missing expert prices for {pid!r}.")
        scores = [self.shape_distance(coord, tuple(dims)) for dims, _, _ in samples]
        best = min(scores)
        groups = defaultdict(list)
        for score, (_, profile, price) in zip(scores, samples, strict=True):
            if score == best:
                groups[self.calibrated_load(profile, layer, rank)].append(price)
        return mean(nearest_price(target, groups) for target in targets)

    def _empirical_quote(self, pid, coord, profiles):
        rank, layer = str(self.labels[pid][0]), self.labels[pid][-1]
        return self._expert_quote(pid, coord, (self.calibrated_load(p, layer, rank) for p in profiles))

    def _quote(self, pid, coord):
        prices = self.body["prices"].get(pid)
        if not prices:
            label = self.labels[pid]
            raise MissingPrice(f"rank {label[0]} {label[1]} {label[3]} {label[4][0][1][:140]} ({pid})")
        near = sorted((self.shape_distance(coord, tuple(a)), v) for a, v in prices)[:4]
        if near[0][0] == 0:
            return near[0][1]
        weights = [1 / d**2 for d, _ in near]
        return sum(w * v for w, (_, v) in zip(weights, near)) / sum(weights)

    def _priced_nodes(self, x, witness=None, routes=None):
        key = bucket(x)
        variants = (witness or {}).get("variants", {}).get(key) or self.bank["variants"].get(key)
        if not variants:
            raise MissingGraph("physical implementation for " + key)
        # Prefer exact calibration coordinates. An unseen context may only reuse
        # a single topology with identical rank ownership and launch bindings.
        options = {v[1] for v in variants}
        if len(options) > 1:
            exact = [v for v in variants if tuple(v[0]) == x[4:]]
            variants = exact or variants
            options = {v[1] for v in variants}
            if len(options) > 1 and len({self.contract(k) for k in options}) == 1:
                # Choose one complete observed implementation, never a mixture
                # of fast kernels from different compilations or ranks.
                support = Counter(v[1] for v in variants)
                options = {min(options, key=lambda k: (-support[k], k))}
        experts = self.bank.get("experts")
        if routes is not None and experts is None:
            raise ValueError("Routes supplied for a workload without expert calibration.")

        @lru_cache(maxsize=None)
        def supplied_load(layer, rank):
            return local_load(routes, layer, rank, self.body["domain"])

        if experts:
            scenarios = experts["scenarios"][key]
            same = [s for s in scenarios if tuple(s[0]) == x[4:]]
            scenarios = same or scenarios
            if routes is not None:
                compatible_routes(routes, experts["profiles"][scenarios[0][2]], self.body["domain"])
                if len(options) > 1 and len({s[1] for s in scenarios}) > 1:

                    def routed_distance(s):
                        return sum(
                            route_distance(supplied_load(layer, r), self.calibrated_load(s[2], layer, r))[1]
                            for r in routes
                            for layer in routes[r]
                        )

                    options = {min(scenarios, key=routed_distance)[1]}
            if len(options) != 1:
                options = {Counter(s[1] for s in scenarios).most_common(1)[0][0]}
        if len(options) != 1:
            raise MissingGraph("ambiguous physical implementation for " + key)
        graph_key = next(iter(options))
        graph = self.graphs[graph_key]
        if experts:
            profile_ids = tuple(sorted(s[2] for s in scenarios if s[1] == graph_key))

        values = {}
        missing = set()
        tasks = {}
        for _, pids in graph["nodes"]:
            for k, scale in pids:
                cache_key = (k, tuple(scale))
                if cache_key not in values:
                    try:
                        coord = axes(self.labels[k][2], x, self.labels[k][0]) + tuple(scale)
                        if experts and k in experts["prices"]:
                            if routes is None:
                                values[cache_key] = self.empirical_quote(k, coord, profile_ids)
                            else:
                                layer, rank = self.labels[k][-1], str(self.labels[k][0])
                                values[cache_key] = self._expert_quote(k, coord, [supplied_load(layer, rank)])
                        else:
                            values[cache_key] = self.quote(k, coord)
                    except MissingPrice as e:
                        missing.add(str(e))
                        rank, mode, family, owner, impl = self.labels[k][:5]
                        group = self.labels[k][5] if len(self.labels[k]) > 5 else None
                        tasks[k] = dict(
                            kind="communication" if group else "operator",
                            family=family, rank=rank, mode=mode, owner=owner,
                            implementation=impl, group=group, coordinates=coord, identity=k,
                        )
        if missing:
            raise MissingPrice(*sorted(missing), tasks=list(tasks.values()))
        replay = self.body.get("replay", {}).get(key, {}).get(graph_key)
        if replay:
            apply_replay(values, self.replay_keys(graph_key), replay["factor"])
        return graph, values

    def _submission_offsets(self, x, graph, regime=None):
        if "submission" not in self.body:
            return None
        table = self.body["submission"]["offsets_us"].get(bucket(x), {})
        key = self.graph_keys.get(id(graph))
        if key not in table:
            raise MissingPrice("submission cadence for " + bucket(x))
        submission = self.body["submission"]
        if submission.get("lifecycle") == "paired":
            if regime is None:
                raise MissingPrice("engine state for " + bucket(x))
            if regime == "repeated" and x[1] not in ("prefill", "mixed"):
                return table[key]
        regime = price_state(submission, bucket(x), regime)
        decision = submission.get("selection", {}).get(bucket(x), {}).get(key)
        if decision and decision["state"] == regime:
            regime = decision["choice"]
        scenarios = submission.get("regimes_us", {}).get(bucket(x), {}).get(key, {}).get(regime, [])
        if scenarios:
            # Rank timings in one sample share the same process and launch history.
            ordered = sorted(scenarios, key=lambda rows: max(row[-1] for row in rows))
            return ordered[(len(ordered)-1)//2]
        if submission.get("lifecycle") == "paired":
            raise MissingPrice(f"submission cadence for {bucket(x)} in {regime}")
        return table[key]

    def submission_scenarios(self, x, regime, *, routes=None):
        """Replay independent joint samples to expose empirical spread in GPU milliseconds."""
        regimes = self.body.get("submission", {}).get("regimes_us", {}).get(bucket(x), {})
        if not regimes:
            return []
        graph, values = self._priced_nodes(x, None, routes)
        key = self.graph_keys.get(id(graph))
        regime = price_state(self.body["submission"], bucket(x), regime)
        decision = self.body["submission"].get("selection", {}).get(bucket(x), {}).get(key)
        states = decision["candidates_ms"] if decision and decision["state"] == regime else [regime]
        instructions = tuple(self._schedule_nodes(graph, values, releases=True))
        return [
            max(self._run_schedule(instructions, graph["ends"], offsets))
            for state in states
            for offsets in regimes.get(key, {}).get(state, ())
        ]

    def execution_graph(self, x, witness=None, routes=None, *, regime=None):
        """Expose the priced distributed core and the rank interfaces for runner lowering."""
        from srl.cost.graph.node import ExecutionGraph, KernelNode, Phase, Stream

        graph, values = self._priced_nodes(x, witness, routes)
        nodes = []
        entries = defaultdict(list)
        offsets = self._submission_offsets(x, graph, regime)
        if offsets is not None:
            for rank, stamps in enumerate(offsets):
                previous = 0.0
                for slot, stamp in enumerate(stamps):
                    name = f"submit/{rank}/{slot}"
                    nodes.append(
                        KernelNode(
                            name,
                            Stream("host-submit", rank),
                            Phase.FORWARD,
                            duration_s=(stamp - previous) * 1e-6,
                            family="submission",
                        )
                    )
                    if slot == 0:
                        entries[rank].append(name)
                    previous = stamp
        ranks_by_node = []
        completions = []
        for i, (parents, prices) in enumerate(graph["nodes"]):
            ranks = {self.labels[k][0] for k, _ in prices}
            for rank in ranks:
                if not any(rank in ranks_by_node[p] for p in parents):
                    entries[rank].append(f"core/{i}")
            ranks_by_node.append(ranks)
            dependencies = [completions[p] for p in parents]
            last_launches = []
            if offsets is not None:
                for (pid, _), (first, last) in zip(prices, graph["release_slots"][i], strict=True):
                    rank = self.labels[pid][0]
                    if first >= 0:
                        dependencies.append(f"submit/{rank}/{first}")
                    if last > first:
                        last_launches.append(f"submit/{rank}/{last}")
            channel = len(prices) > 1
            transfer = graph.get("expert_transfers", {}).get(str(i))
            nodes.append(
                KernelNode(
                    f"core/{i}",
                    Stream("compiled", i),
                    Phase.SYNC if channel else Phase.FORWARD,
                    family="ep." + transfer["stage"] if transfer else "collective" if channel else None,
                    duration_s=min(values[k, tuple(size)] for k, size in prices) * 1e-6,
                    depends_on=tuple(dependencies),
                    origins=tuple(dict.fromkeys(self.labels[k][3] for k, _ in prices)),
                )
            )
            finish = f"core/{i}"
            if last_launches:
                nodes.append(
                    KernelNode(
                        f"complete/{i}",
                        Stream("compiled", i),
                        Phase.FORWARD,
                        duration_s=0.0,
                        depends_on=(finish, *last_launches),
                        family="submission",
                    )
                )
                finish = f"complete/{i}"
            completions.append(finish)
        exits = {r: [completions[i] for i in end] for r, end in enumerate(graph["ends"])}
        return ExecutionGraph(tuple(nodes)), dict(entries), exits

    def estimate(self, x, witness=None, routes=None, *, regime=None):
        graph, values = self._priced_nodes(x, witness, routes)
        offsets = self._submission_offsets(x, graph, regime)
        return self._scheduled_ranks(graph, values, offsets)

    def _scheduled_ranks(self, graph, values, offsets):
        instructions = self._schedule_nodes(graph, values, releases=offsets is not None)
        return self._run_schedule(instructions, graph["ends"], offsets)

    def _schedule_nodes(self, graph, values, *, releases):
        """Resolve fixed prices and release slots once for all joint submission samples."""
        for i, (parents, prices) in enumerate(graph["nodes"]):
            slots = ()
            if releases:
                slots = tuple(
                    (self.labels[pid][0], first, last)
                    for (pid, _), (first, last) in zip(prices, graph["release_slots"][i], strict=True)
                    if first >= 0
                )
            yield parents, min(values[k, tuple(scale)] for k, scale in prices), slots

    @staticmethod
    def _run_schedule(instructions, ends, offsets):
        times = []
        for parents, duration, slots in instructions:
            ready = times[parents[0]] if len(parents) == 1 else max((times[p] for p in parents), default=0)
            submitted = 0
            for rank, first, last in slots:
                ready = max(ready, offsets[rank][first])
                submitted = max(submitted, offsets[rank][last])
            times.append(max(submitted, ready + duration))
        return [max(times[i] for i in end) / 1000 for end in ends]

    def check_checkpoint(self, checkpoint):
        if (
            hashlib.sha256((Path(checkpoint) / "config.json").read_bytes()).hexdigest()
            != self.body["domain"]["config"]
        ):
            raise ValueError("Workload pricing checkpoint mismatch.")

    def resolved(self, phase, n, actual):
        options = self.body["dispatches"].get(f"{phase}/{n}/{actual}", [])
        if len(options) != 1:
            raise MissingPrice(f"Supply the actual backend dispatch for {phase}/{n}/{actual}.")
        return options[0]

    def _predict_ranks(self, x, history, routes=None):
        # A failed lookup must not consume the only startup observation.
        current = history or self.history
        trial = current.copy()
        ranks = self.estimate(x, routes=routes, regime=trial.advance(bucket(x)))
        current.seen = trial.seen
        return ranks

    def scheduled_time(self, requests, history):
        """Price a speculative TP step without committing the engine's submission history."""
        if not requests:
            return 0.0, history
        rows = [(c, p, q) for _, c, p, q in requests]
        after = history.copy()
        ms, _ = self.distributed_step({str(r): rows for r in range(self.body["domain"]["tp"])}, history=after)
        return ms * 1e-3, after

    def distributed_step(self, requests, routes=None, *, deployment=None, dispatch=None, history=None):
        if deployment is not None and deployment != self.body["domain"]["config"]:
            raise ValueError("Unsupported routed workload or different checkpoint.")
        domain = self.body["domain"]
        if domain.get("dp", 1) > 1:
            keys = set(map(str, range(world_size(domain))))
            if set(requests) != keys or not isinstance(dispatch, dict) or set(dispatch) != keys:
                raise ValueError("Joint DP estimation requires every rank's layout and resolved dispatch.")
            rows = [
                dict(layout=requests[str(r)], dispatch=dispatch[str(r)], dummy=not requests[str(r)])
                for r in range(len(keys))
            ]
            x = features(joint_step(rows, domain))
            ranks = self._predict_ranks(x, history, routes)
            return max(ranks), dict(enumerate(ranks))
        tp = domain["tp"]
        if set(requests) != set(map(str, range(tp))) or any(layout != requests["0"] for layout in requests.values()):
            raise ValueError("Expected identical scheduled requests on every TP participant.")
        layout = requests["0"]
        total = sum(q for c, p, q in layout)
        x = features(dict(layout=layout, dispatch=dispatch or ["unresolved", total]))
        if dispatch is None:
            mode, padded = self.resolved(x[1], x[3], x[4])
            x = (mode, x[1], padded, *x[3:])
        ranks = self._predict_ranks(x, history, routes)
        return max(ranks), dict(enumerate(ranks))

    def predict(self, workload, *, history=None):
        if self.body["domain"].get("dp", 1) > 1:
            raise ValueError("Use distributed_step with jointly scheduled DP layouts.")
        if not workload.n_tokens:
            return 0.0
        n, actual = workload.request_count, int(workload.n_tokens)
        mode, padded = self.resolved(workload.phase, n, actual)
        # The compact simulator omits the longest sequence. Look up prices using
        # the observed dimensions only.
        pre_q = actual - (n - workload.prefill_reqs) if workload.phase != "decode" else 0
        if workload.phase != "decode" and workload.prefill_work <= 0:
            raise MissingPrice("Supply the scheduler's prefill work for a compact mixed/prefill step.")
        kv = workload.ctxsum + workload.prefill_work + pre_q / 2
        x = (mode, workload.phase, padded, n, actual, kv, None)
        return max(self._predict_ranks(x, history)) * 1e-3


def score(
    artifact,
    root,
    witness_root=None,
    verify=False,
    routing_plan=None,
    *,
    submission_support=False,
    engine_state="fresh",
    prior_dispatches=(),
):
    from .workload_gaps import CalibrationQueue
    from .workload_program import SCHEMA, GraphProgram

    program = GraphProgram(artifact) if artifact["schema"] == SCHEMA else None
    base = program.panels[0] if program else WorkloadPrices(artifact)
    queue = CalibrationQueue(base.body["domain"])
    generated = {}
    model = base
    target = inventory(root)
    if program and (
        witness_root
        or target.get("sampled_routes")
        or target.get("calibration_waves")
        or target["sampled"]
        or target.get("outer_trace")
        or target.get("submission_probe")
        or input_ids(target).intersection(program.body["calibration_prompts"])
    ):
        raise ValueError("A frozen program requires uninstrumented targets with disjoint prompts.")
    if engine_state != "fresh" and model.body.get("submission", {}).get("lifecycle") != "paired":
        raise ValueError("Explicit initial or warm evaluation requires paired submission calibration.")
    if target["domain"] != model.body["domain"]:
        raise ValueError("Target compiler, backend or rank deployment changed.")
    if "submission" in model.body and (
        witness_root or target["sampled"] or target.get("outer_trace") or target.get("submission_probe")
    ):
        raise ValueError("Frozen submission prediction requires a target without trace or submission probes.")
    if verify and (
        target["sampled"] or target.get("outer_trace") or input_ids(target) & set(model.body["calibration_prompts"])
    ):
        raise ValueError("Verification needs disjoint prompts and a profiler-free wall reference.")
    if model.bank.get("experts") and (
        witness_root
        or target.get("sampled_routes")
        or (verify and target.get("calibration_waves"))
        or target["sampled"]
        or target.get("outer_trace")
        or target.get("submission_probe")
    ):
        raise ValueError("MoE workload prediction requires independent calibration and uninstrumented target steps.")
    witness = None
    if witness_root:
        roots = [witness_root] if isinstance(witness_root, Path) else witness_root

        def input_batches(run):
            return [(c["api"], [r["prompt_digest"] for r in c["requests"]]) for c in run["calls"]]

        for source in roots:
            data = inventory(source)
            if data["domain"] != target["domain"] or input_batches(data) != input_batches(target):
                raise ValueError("Structural witness and target differ.")
        witness = collect_graphs(roots, bind_slots=model.body.get("binding_version", 1) >= 2)
        model.graphs.update(witness["graphs"])
        model.labels.update(witness["labels"])
    calls = []
    history = SubmissionHistory(engine_state)
    history.seen.update(prior_dispatches)
    if routing_plan is not None and set(routing_plan) != {c["folder"] for c in target["calls"]}:
        raise ValueError("The routing plan must cover every client call.")
    for call in target["calls"]:
        folder = root / call["folder"]
        steps = trajectory(folder, target["domain"])
        supplied = routing_plan[call["folder"]] if routing_plan is not None else None
        if routing_plan is not None and (
            not isinstance(supplied, dict) or set(supplied) != set(steps) or any(not v for v in supplied.values())
        ):
            raise ValueError("The routing plan must cover every scheduler step.")
        predictions = {}
        missing = Counter()
        phases = Counter()
        by_dispatch = defaultdict(Counter)
        support = {}
        sources = defaultdict(Counter)
        for bid, step in steps.items():
            layout = StepLayout.from_step(step, target["domain"]["tp"])
            x = layout.features
            dispatch = bucket(x)
            regime = history.advance(dispatch)
            phases[x[1]] += 1
            status = by_dispatch[dispatch]
            status["steps"] += 1
            try:
                if program:
                    binding = program.bind(layout, width=len(call["requests"]))
                    model = binding.core
                    if binding.method == "generated":
                        generated[binding.source] = model.body["lowering"]
                        if supplied is not None and base.bank.get("experts"):
                            raise MissingPrice("Explicit route evidence required for generated MoE costs.")
                    status[binding.method] += 1
                    sources[dispatch][binding.source] += 1
                if "physical_variants" not in status:
                    candidates = {k for _, k in model.bank["variants"].get(dispatch, [])}
                    status["physical_variants"] = len(candidates)
                    if len(candidates) > 1:
                        status["implementation_contracts"] = len({model.contract(k) for k in candidates})
                routes = supplied[bid] if supplied is not None else None
                predictions[bid] = (
                    binding.estimate(regime, routes) if program else model.estimate(x, witness, routes, regime=regime)
                )
                if submission_support and x[1] in ("prefill", "mixed"):
                    samples = model.submission_scenarios(x, regime, routes=routes)
                    support[bid] = {
                        "state": regime,
                        "price_state": price_state(model.body.get("submission", {}), bucket(x), regime),
                        "samples": len(samples),
                        "empirical_min_ms": min(samples, default=None),
                        "empirical_max_ms": max(samples, default=None),
                    }
                status["covered"] += 1
                status["predicted_gpu_ms"] += max(predictions[bid])
            except MissingPrice as e:
                missing.update(e.args)
                if program:
                    queue.add(layout, e)
                if isinstance(e, MissingGraph):
                    status["missing_graph_steps"] += 1
        for row in by_dispatch.values():
            withhold_partial_total(row)
        outside = None if program else base.body["outside_ms_per_step"].get(call["api"])
        gpu = sum(max(v) for v in predictions.values())
        full = len(predictions) == len(steps) and outside is not None
        wall = gpu + len(steps) * outside if full else None
        result = dict(
            requests=call["requests"],
            steps=len(steps),
            covered=len(predictions),
            phases=dict(phases),
            missing=dict(missing),
            by_dispatch=dict(by_dispatch),
            ranks_ms_by_step=predictions,
            covered_gpu_ms=gpu,
            outside_ms_per_step=outside,
            predicted_wall_ms=wall,
        )
        if program:
            result["price_sources"] = {k: dict(v) for k, v in sources.items()}
            result["predicted_gpu_ms"] = gpu if len(predictions) == len(steps) else None
        if submission_support:
            result["submission_support"] = support
        refs = None
        if verify:
            refs = rank_times(folder, steps, world_size(target["domain"]))
            ref = {bid:max(t[bid] for t in refs) for bid in steps}
            for bid, step in steps.items():
                if bid in predictions:
                    by_dispatch[bucket(features(step))]["covered_measured_gpu_ms"] += ref[bid]
            actual = read(folder / "wall.json")["elapsed_ms"]
            result.update(
                measured_wall_ms=actual,
                measured_gpu_ms=sum(ref.values()),
                covered_measured_gpu_ms=sum(ref[k] for k in predictions),
                wall_error_pct=100 * (wall / actual - 1) if full else None,
            )
        if target["domain"].get("dp", 1) > 1:
            result["rounds"] = report_rounds(steps,predictions,target["domain"],features,refs)
        calls.append(result)
    return dict(
        artifact_sha256=artifact["sha256"],
        engine_state=engine_state,
        calls=calls,
        routing_policy=("supplied" if routing_plan is not None else "empirical")
        if base.bank.get("experts")
        else None,
        **(
            dict(
                completion="Incomplete" if queue.tasks else "Complete",
                predicted_gpu_ms=None if queue.tasks else sum(c["predicted_gpu_ms"] for c in calls),
                dispatch_history=sorted(history.seen),
                calibration=queue.report(),
                generated=generated,
            )
            if program
            else {}
        ),
        rejected_witness_samples=witness["rejected"] if witness else [],
    )


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    for name in ("build", "extend"):
        build = cmd.add_parser(name)
        if name == "extend":
            build.add_argument("--artifact", type=Path, required=True)
        build.add_argument("--calibration", type=Path, nargs="+", required=name == "build", default=[])
        build.add_argument("--projections", type=Path, nargs="+", default=[])
        build.add_argument("--replays", type=Path, nargs="+", default=[])
        build.add_argument("--startups", type=Path, nargs="+", default=[], help="Independent initial/primed pairs.")
    plan = cmd.add_parser("plan")
    inputs = plan.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--steps", type=Path)
    inputs.add_argument("--admissions", type=Path, help="Ordered prompt lengths and optional arrival waves.")
    plan.add_argument("--artifact", type=Path, required=True)
    plan.add_argument("--inspect", action="store_true")
    plan.add_argument("--engine-state", choices=ENGINE_STATES, default="fresh")
    f = cmd.add_parser("fit")
    f.add_argument("--kernels", type=Path, nargs="+", required=True)
    f.add_argument("--routes", type=Path, nargs="+", default=[])
    f.add_argument("--submissions", type=Path, nargs="+", default=[])
    f.add_argument("--clean", type=Path, required=True)
    for name in ("predict", "verify"):
        s = cmd.add_parser(name)
        s.add_argument("--artifact", type=Path, required=True)
        s.add_argument("--capture", type=Path, required=True)
        s.add_argument("--engine-state", choices=ENGINE_STATES, default="fresh")
        s.add_argument(
            "--submission-support",
            action="store_true",
            help="Report the independent samples supporting each prefill estimate.",
        )
        s.add_argument("--routing-plan", type=Path, help="Optional per-call and per-step rank expert histograms.")
        s.add_argument("--witness", type=Path, nargs="+")
    for sub in cmd.choices.values():
        sub.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.action == "plan":
        from .workload_program import GraphProgram

        program = GraphProgram(read(a.artifact))
        if a.admissions:
            result = program.plan_admissions(**read(a.admissions), engine_state=a.engine_state, inspect=a.inspect)
        else:
            result = program.plan(read(a.steps), engine_state=a.engine_state, inspect=a.inspect)
        save(a.out, result)
        return result
    if a.action in ("build", "extend"):
        from .workload_program import build as build_program
        from .workload_program import extend

        kwargs = dict(
            roots=a.calibration, projections=map(read, a.projections), replays=a.replays, startups=a.startups
        )
        result = build_program(**kwargs) if a.action == "build" else extend(read(a.artifact), **kwargs)
        save(a.out, result)
        return result
    result = (
        freeze(a.kernels, a.clean, a.submissions, a.routes)
        if a.action == "fit"
        else score(
            read(a.artifact), a.capture, a.witness, a.action == "verify",
            read(a.routing_plan) if a.routing_plan else None,
            submission_support=a.submission_support, engine_state=a.engine_state,
        )
    )
    save(a.out, result)
