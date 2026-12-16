"""Price a frozen panel and schedule its physical operations."""

import hashlib
import math
from collections import Counter, defaultdict
from functools import cached_property, lru_cache
from pathlib import Path
from statistics import mean

from srl.cost.graph.evidence import digest

from .adapter import RolloutProgram
from .capture import bucket, features
from .coverage import AmbiguousImplementation, MissingGraph, MissingPrice
from .lower.bank import load_orders, load_rows
from .lower.physical import LOGIT_KINDS, axes, implementation_contract
from .lower.topology import ScheduleTemplates
from .operator_prices import RolloutOperatorTable
from .replay_pricing import apply_replay, checked_price, replay_keys
from .replica_steps import joint_step, rank_features, with_logits, world_size
from .routing import compatible_routes, local_load, nearest_price, route_distance
from .submission import representative_submission, submission_choice


def distance(a, b):
    return sum(
        abs(math.log2(max(1, x) / max(1, y))) for x, y in zip(a, b, strict=True) if x is not None and y is not None
    )


class WorkloadPrices(RolloutProgram):
    SCHEMA = "workload.prices.v4"

    def __init__(self, artifact, *, templates=None):
        if artifact["schema"] != self.SCHEMA or digest(artifact["body"]) != artifact["sha256"]:
            raise ValueError("Corrupt workload pricing artifact.")
        if templates is not None:
            self.templates = templates
        super().__init__(artifact["body"])

    @classmethod
    def for_quote(cls, body, row, templates):
        """Bind interpolated coordinates to a loaded order without compiling or serializing a graph."""
        result = cls.__new__(cls)
        result.templates = templates
        RolloutProgram.__init__(result, dict(body, quote=row))
        return result

    def _build_runtime(self):
        self.bank = self.body["bank"]
        if "quote" in self.body:
            row = self.body["quote"]
            self.rows = {row.key: row}
        else:
            if "graphs" in self.bank:
                load_orders(self.templates, self.bank["graphs"])
            self.rows = load_rows(self.templates, self.bank)
        self.labels = dict(self.bank["labels"])
        self.route_coordinates = {
            dispatch: {tuple(coord) for coord, _, _ in rows}
            for dispatch, rows in self.bank.get("experts", {}).get("scenarios", {}).items()
        }
        self.replay_dispatches = {
            d for d, rows in self.bank["variants"].items()
            if d.startswith("FULL/decode/") and len({key for _, key in rows}) == 1
        }
        self.contract = lru_cache(maxsize=None)(lambda key: implementation_contract(self.rows[key], self.labels))
        self.replay_keys = lru_cache(maxsize=None)(lambda key: replay_keys(self.rows[key], self.labels))
        self.price_groups = lru_cache(maxsize=None)(self._price_groups)
        self.quote = lru_cache(maxsize=131072)(self._quote)
        self.shape_distance = lru_cache(maxsize=32768)(distance)
        self.empirical_quote = lru_cache(maxsize=131072)(self._empirical_quote)
        self.calibrated_load = lru_cache(maxsize=32768)(self._calibrated_load)

    def _calibrated_load(self, profile, layer, rank):
        return local_load(self.bank["experts"]["profiles"][profile], layer, rank, self.body["domain"])

    def _split_price(self, pid, coord):
        # Output row counts are exact, including the distinction between zero and one.
        n = 4 if self.labels[pid][2] in LOGIT_KINDS else 3
        return tuple(coord[:n]), tuple(coord[n:])

    def _price_groups(self, pid, routed):
        """Index each implementation once. Only the inner numeric coordinates reach distance()."""
        table = self.bank["experts"] if routed else self.body
        groups = defaultdict(list)
        for coord, *observation in table["prices"][pid]:
            dispatch, dims = self._split_price(pid, coord)
            groups[dispatch].append((dims, *observation))
        return groups

    def samples(self, pid, dispatch, *, routed=False):
        table = self.bank["experts"] if routed else self.body
        if pid in table["prices"] and (rows := self.price_groups(pid, routed).get(dispatch)):
            for row in rows:
                checked_price(row[-1], pid)
            return rows
        rank, mode, _, owner = self.labels[pid][:4]
        raise MissingPrice(f"rank {rank} {mode} {owner} {dispatch} ({pid})")

    def _expert_quote(self, pid, coord, targets):
        """Resolve the shape once before comparing routes within the closest observations."""
        rank, layer = str(self.labels[pid][0]), self.labels[pid][-1]
        dispatch, target = self._split_price(pid, coord)
        samples = self.samples(pid, dispatch, routed=True)
        scores = [self.shape_distance(target, dims) for dims, _, _ in samples]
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
        dispatch, target = self._split_price(pid, coord)
        prices = self.samples(pid, dispatch)
        near = sorted((self.shape_distance(target, a), v) for a, v in prices)[:4]
        if near[0][0] == 0:
            return near[0][1]
        weights = [1 / d**2 for d, _ in near]
        return sum(w * v for w, (_, v) in zip(weights, near)) / sum(weights)

    def _priced_nodes(self, x, witness=None, routes=None):
        key = bucket(x)
        modes = tuple(rank_features(x, r)[0] for r in range(world_size(self.body["domain"])))
        if any(r not in self.templates.modes.get(mode, {}) for r, mode in enumerate(modes)):
            raise MissingGraph("execution order for " + x[0])
        variants = self.bank["variants"].get(key)
        if witness:
            # A structural capture samples only some contexts within a dispatch.
            observed = witness["variants"].get(key, ())
            variants = [v for v in observed if tuple(v[0]) == x[4:]] or variants
        if not variants:
            raise MissingPrice("operator prices for " + key)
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
            raise AmbiguousImplementation("ambiguous physical implementation for " + key)
        row_key = next(iter(options))
        graph = self.rows[row_key]
        if modes not in self.templates.joint or self.templates.joint[modes][0] is not graph.binding.plan.order:
            raise ValueError("The price binding disagrees with the rank execution modes.")
        if experts:
            profile_ids = tuple(sorted(s[2] for s in scenarios if s[1] == row_key))

        values = {}
        missing = set()
        tasks = {}
        for pids in graph.cells:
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
        replay = self.body.get("replay", {}).get(key, {}).get(row_key)
        if replay:
            apply_replay(values, self.replay_keys(row_key), replay["factor"])
        return graph, values

    def _submission_offsets(self, x, graph, regime=None):
        if "submission" not in self.body:
            return None
        table = self.body["submission"]["offsets_us"].get(bucket(x), {})
        key = graph.key
        if key not in table:
            raise MissingPrice("submission cadence for " + bucket(x))
        submission = self.body["submission"]
        if submission.get("lifecycle") == "paired":
            if regime is None:
                raise MissingPrice("engine state for " + bucket(x))
            if regime == "repeated" and x[1] not in ("prefill", "mixed"):
                return table[key]
        regime, decision = submission_choice(submission, bucket(x), key, regime, x)
        if decision:
            regime = decision["choice"]
        scenarios = submission.get("regimes_us", {}).get(bucket(x), {}).get(key, {}).get(regime, [])
        if scenarios:
            return representative_submission(scenarios)
        if submission.get("lifecycle") == "paired":
            raise MissingPrice(f"submission cadence for {bucket(x)} in {regime}")
        return table[key]

    def submission_scenarios(self, x, regime, *, routes=None):
        """Replay independent joint samples to expose empirical spread in GPU milliseconds."""
        regimes = self.body.get("submission", {}).get("regimes_us", {}).get(bucket(x), {})
        if not regimes:
            return []
        graph, values = self._priced_nodes(x, None, routes)
        key = graph.key
        regime, decision = submission_choice(self.body["submission"], bucket(x), key, regime, x)
        states = decision["candidates_ms"] if decision else [regime]
        return [
            max(self._scheduled_ranks(graph, values, offsets))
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

    @cached_property
    def tables(self):
        return {}

    def table(self, order):
        if order.identity not in self.tables:
            self.tables[order.identity] = RolloutOperatorTable(order)
        return self.tables[order.identity]

    def prepare(self, x, regime):
        """Freeze one independently priced operator vector for an immutable search snapshot."""
        coordinate = (tuple(x), regime)
        if coordinate not in self.prepared:
            graph, values = self._priced_nodes(x)
            offsets = self._submission_offsets(x, graph, regime)
            plan = self.schedule_template(graph)
            row = self.table(plan.order).bind(plan, graph.cells, values, offsets, retain=coordinate)
            if row.missing:
                raise MissingPrice("Incomplete operator panel.")
            self.prepared[coordinate] = plan, graph.key, len(values)
        return self.prepared[coordinate]

    def estimate(self, x, witness=None, routes=None, *, regime=None):
        if witness is None and routes is None:
            coordinate = (tuple(x), regime)
            if prepared := self.prepared.get(coordinate):
                plan, _, _ = prepared
                return self.tables[plan.identity][coordinate].finish_ms(plan.order)
        graph, values = self._priced_nodes(x, witness, routes)
        offsets = self._submission_offsets(x, graph, regime)
        return self._scheduled_ranks(graph, values, offsets)

    def _scheduled_ranks(self, graph, values, offsets):
        plan = self.schedule_template(graph)
        row = self.table(plan.order).bind(plan, graph.cells, values, offsets)
        return row.finish_ms(plan.order)

    @cached_property
    def prepared(self):
        return {}

    @cached_property
    def templates(self):
        """Standalone price panels own a registry unless a program supplies a shared one."""
        return ScheduleTemplates()

    @staticmethod
    def schedule_template(graph):
        return graph.binding.plan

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

    def _scheduled_seconds(self, requests, history):
        rows = [(c, p, q) for _, c, p, q in requests]
        ms, _ = self.distributed_step({str(r): rows for r in range(self.body["domain"]["tp"])}, history=history)
        return ms * 1e-3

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

    def predict(self, workload, *, history=None, logits=None):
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
        return max(self._predict_ranks(with_logits(x, logits), history)) * 1e-3
