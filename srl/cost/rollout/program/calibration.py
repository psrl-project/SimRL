"""Join independent observations and freeze a panel of physical operation prices."""

from collections import defaultdict
from pathlib import Path
from statistics import median

from srl.cost.graph.evidence import digest, read

from .capture import bucket, features, input_ids, inventory, measured, trajectory, wall_time_ms
from .compiler_window import WindowReader, read_trace
from .lower.bank import BankBuilder
from .lower.physical import axes, physical_graph
from .lower.semantics import RankSemantics
from .partitions import rank_plan, structures
from .pricing import WorkloadPrices
from .replica_steps import world_size
from .routing import index_routes
from .routing import validate as validate_routes
from .submission import calibrate


def observe(root, consume, route_index=None):
    record = inventory(root)
    if not record["sampled"]:
        raise ValueError("A physical graph witness requires kernel samples.")
    tp = world_size(record["domain"])
    rejected = []
    defs = {r: RankSemantics(rows) for r, rows in structures(root, range(tp)).items()}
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
                    rows, _ = WindowReader(read_trace(trace)).window(int(bid), native[r], list(defs[r].regions))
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


def collect_graphs(roots, price_samples=None, *, bind_slots=True, route_index=None):
    builder, variants, labels = BankBuilder(), defaultdict(list), {}

    profiles, routed_prices, scenarios = {}, defaultdict(list), defaultdict(list)

    def add(x, plans, defs, routes):
        graph, ids, observed = physical_graph(
            x,
            plans,
            defs,
            pricing=price_samples is not None,
            bind_slots=bind_slots,
            routes=routes,
        )
        key = digest(graph)
        builder.add(key, graph, ids)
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
    if not builder.rows and price_samples is not None:
        raise ValueError(f"No complete physical graph samples. First rejection: {rejected[:1]}")
    bank = builder.record(variants=dict(variants), labels=labels, rejected=rejected)
    if price_samples is not None and bind_slots:
        bank["collective_pricing"] = "joint_service"
    if route_index is not None:
        if not routed_prices:
            raise ValueError("No physical nodes bound to the observed expert layers.")
        bank["experts"] = dict(profiles=profiles, prices=dict(routed_prices), scenarios=dict(scenarios))
    return bank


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
    bank = collect_graphs(kernel_roots, samples, route_index=routes)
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
        wall = wall_time_ms(read(folder / "wall.json"))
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
    artifact = dict(schema=WorkloadPrices.SCHEMA, sha256=digest(body), body=body)
    if body.get("submission", {}).get("lifecycle") == "paired":
        from .submission import select_non_jit_samples

        body["submission"]["selection"] = select_non_jit_samples(WorkloadPrices(artifact), clean_root, clean)
        artifact["sha256"] = digest(body)
    return artifact
