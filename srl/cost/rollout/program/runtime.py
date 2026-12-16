"""Bind scheduled requests to calibrated physical regions."""

from collections import OrderedDict, defaultdict
from functools import cached_property, lru_cache, partial

from srl.cost.graph.evidence import digest

from . import replay_schedule
from .adapter import RolloutProgram, compact
from .bound import BoundRolloutStep
from .coverage import CalibrationQueue, MissingGraph, MissingPrice, NeedCalibration, request
from .fit import SCHEMA, restore
from .guards import DispatchGuards
from .layout import RankLayout, StepLayout, admission_prefixes
from .lower.bank import load_orders
from .lower.bind import interpolate, observed
from .lower.projections import index_projections, prepare_interval
from .lower.replay import single_token
from .lower.topology import ScheduleTemplates
from .model import ModelProgram
from .pricing import WorkloadPrices
from .replica_steps import joint_step, world_size
from .submission import SubmissionHistory


class ParameterizedRolloutProgram(RolloutProgram):
    """One inference program with independently scoped measurements for each deployment."""

    def __init__(self, artifact, *, allow_approximation=False, orders=None):
        if artifact["schema"] != SCHEMA or digest(artifact["body"]) != artifact["sha256"]:
            raise ValueError("Corrupt graph program.")
        self._stored = orders
        super().__init__(artifact["body"], allow_approximation=allow_approximation)

    @cached_property
    def templates(self):
        return ScheduleTemplates()

    def _build_runtime(self):
        body = self.body
        if body["domain"].get("pp", 1) != 1:
            raise ValueError("Pipeline schedules are supported only for Megatron training.")
        self.program = ModelProgram(body["fx"])
        self.projections = index_projections(body["domain"], body["projections"])
        lookup = partial(interpolate, self, allow_approximation=self.allow_approximation)
        self._interpolate = lru_cache(maxsize=32)(lookup)
        self.observed = lru_cache(maxsize=32)(partial(observed, self))
        self.interval = lru_cache(maxsize=8)(partial(prepare_interval, self))
        load_orders(self.templates, body["graphs"], stored=self.__dict__.pop("_stored", None))
        self.rebound = OrderedDict()
        self.panels = []
        self.index = defaultdict(dict)
        self.guards = DispatchGuards(body["policy"], world_size(body["domain"]))
        self.dispatches = self.guards.observed
        self.descriptors = {}
        for i, item in enumerate(body["panels"]):
            model = WorkloadPrices(item["prices"], templates=self.templates)
            if item["replay"]:
                replay = {**model.body.get("replay", {}), **item["replay"]}
                model.body = dict(model.body, replay=replay)
            if model.body["domain"] != body["domain"]:
                raise ValueError("Mismatched deployment in graph program.")
            self.panels.append(model)
            for guard in item["guards"]:
                layout = restore(guard)
                if len(layout.ranks) != world_size(body["domain"]) or layout.dispatch not in model.bank["variants"]:
                    raise ValueError("Layout points to an incompatible physical graph.")
                self.index[layout.signature][i] = layout
                self.descriptors.setdefault(layout.signature, layout)
                self.guards.register(layout)
        full = self.templates.joint.get(("FULL",) * world_size(body["domain"]))
        self.replay = replay_schedule._compile(full[0]) if full else None
        if not self.index:
            raise ValueError("Unbound program.")

    def preload(self):
        """Compile the observed operators, clock regimes and replay schedules without a target request."""
        gaps = CalibrationQueue(self.body["domain"])
        if self.replay is not None:
            try:
                _ = self.replay.native
            except ModuleNotFoundError as exc:
                if exc.name != "srl._engine_cpp":
                    raise
        for index, item in enumerate(self.body["panels"]):
            model = self.panels[index]
            for record in item["guards"]:
                layout = restore(record)
                self.guards.check(layout)
                self.program.bind(layout)
                x = layout.features
                # Only load actual calibration coordinates. A repeated decode
                # with another context keeps its dynamic attention lookup.
                states = {"repeated"}
                submission = model.body.get("submission", {})
                if submission.get("lifecycle") == "paired":
                    states.update(submission.get("price_states", {}).get(layout.dispatch, {}))
                for state in sorted(states):
                    try:
                        model.prepare(x, state)
                        if self.replay is not None and state == "repeated" and single_token(layout):
                            model.table(self.replay.order).replay(model, x)
                    except MissingPrice as exc:
                        gaps.add(layout, exc)
        return dict(
            topologies=len(self.templates.orders),
            bindings=len(self.templates.bindings),
            prepared=sum(len(p.prepared) for p in self.panels),
            calibration=gaps.report(),
        )

    def decode_coverage(self, widths=None):
        """Plan finite one-token decode probes. No sequence or target timing is synthesized."""
        if self.body["domain"].get("dp", 1) != 1:
            raise ValueError("Distributed replicas require a joint request layout.")
        buckets = self.guards.decode_buckets()
        known = defaultdict(set)
        for index, item in enumerate(self.body["panels"]):
            model = self.panels[index]
            for record in item["guards"]:
                layout = restore(record)
                if single_token(layout):
                    for _, key in model.bank["variants"][layout.dispatch]:
                        plan = model.schedule_template(model.rows[key])
                        known[layout.ranks[0].tokens, layout.ranks[0].padded].add(plan.identity)
        tasks = []
        covered = []
        for n in sorted(set(buckets if widths is None else widths)):
            if type(n) is not int or n < 1:
                raise ValueError("A decode width must be a positive integer.")
            mode, padded = buckets.get(n, (None, None))
            variants = known.get((n, padded), ()) if mode == "FULL" else ()
            if len(variants) == 1:
                covered.append(dict(active=n, padded=padded, topology=next(iter(variants))))
                continue
            kind = "dispatch" if not mode else "dependency" if len(variants) > 1 else "operator"
            tasks.append(request(kind, active=n, mode=mode, padded=padded, logits=n))
        return dict(scope="observed_full_decode", covered=covered, tasks=tasks)

    def cpp_step_pricer(self):
        price_step = partial(self._scheduled_seconds, cpp_replay=True)
        return partial(self._quote_schedule, price_step)

    def _scheduled_seconds(self, requests, history, *, cpp_replay=False):
        rows = tuple((c, p, q) for _, c, p, q in requests)
        total = sum(q for _, _, q in rows)
        rank = RankLayout("unresolved", total, rows)
        mode, padded = self.resolve_rows(rank)
        local = RankLayout(mode, padded, rows, tuple(rid for rid, *_ in requests))
        layout = StepLayout((local,) * self.body["domain"]["tp"])
        # The engine already supplied a private successor for this quote.
        bound = self.bind(layout)
        times = bound.estimate(history.advance(layout.dispatch), cpp_replay=cpp_replay)
        if bound.method == "approximate":
            history.approximated |= {layout.dispatch}
        return max(times) * 1e-3

    def source(self, index):
        return self.body["panels"][index]["prices"]["sha256"]

    def check_checkpoint(self, checkpoint):
        self.panels[0].check_checkpoint(checkpoint)

    def choose(self, indices, width):
        return min(indices, key=lambda j: (width not in self.body["panels"][j]["widths"], j))

    def bind(self, layout: StepLayout, *, width=None):
        if len(layout.ranks) != world_size(self.body["domain"]):
            raise ValueError("Layout does not cover the deployment.")
        self.guards.check(layout)
        try:
            self.program.bind(layout)
        except ValueError as exc:
            raise MissingGraph(str(exc), [request("semantics", reason=str(exc))]) from exc
        key = layout.signature
        indices = self.index.get(key)
        if not indices:
            if any(i not in self.templates.modes.get(r.mode, {}) for i, r in enumerate(layout.ranks)):
                raise MissingGraph(
                    "Missing execution order for " + layout.features[0],
                    [request("dependency", mode=layout.features[0])],
                )
            try:
                if single_token(layout):
                    # Cache the price panel for this width across changing KV contexts.
                    cache_key = (key, width)
                    if cache_key not in self.rebound:
                        core = self._interpolate(layout.geometry(), width)
                        self.rebound[cache_key] = core
                        if len(self.rebound) > 32:
                            self.rebound.popitem(last=False)
                    self.rebound.move_to_end(cache_key)
                    core = self.rebound[cache_key]
                else:
                    core = self._interpolate(layout.geometry(), width)
            except MissingPrice:
                raise
            except ValueError as exc:
                raise NeedCalibration(str(exc), [request("implementation", reason=str(exc))]) from exc
            evidence = core.body["lowering"]
            method = "approximate" if evidence.get("approximate") else "generated"
            return BoundRolloutStep(core, layout.features, evidence["price_row"], method, self.replay)
        index = self.choose(indices, width)
        method = "exact" if width is None or width in self.body["panels"][index]["widths"] else "shared"
        return BoundRolloutStep(self.panels[index], layout.features, self.source(index), method, self.replay)

    def _plan_step(self, item, history, queue, recommendations, inspect, width=None):
        domain = self.body["domain"]
        if domain.get("dp", 1) > 1:
            item = joint_step(item["ranks"], domain)
        elif "dispatch" not in item:
            total = sum(q for _, _, q in item["layout"])
            item = dict(item, dispatch=["unresolved", total])
        layout = StepLayout.from_step(item, domain["tp"])
        result = {}
        try:
            if layout.ranks[0].mode == "unresolved":
                try:
                    mode, padded = self.resolve_rows(layout.ranks[0])
                except MissingGraph as exc:
                    # Even an unresolved first step consumes the process startup.
                    history.advance(layout.dispatch)
                    raise NeedCalibration(str(exc), [request("dispatch", reason=str(exc))]) from exc
                layout = StepLayout.from_step(dict(item, dispatch=[mode, padded]), domain["tp"])
            state = history.advance(layout.dispatch)
            result.update(dispatch=layout.dispatch, regime=state)
            bound = self.bind(layout, width=width)
            result["method"] = bound.method
            if inspect:
                result["ranks"] = self.program.inspect(layout)
                graph, _ = bound.core._priced_nodes(layout.features)
                result["channels"] = self.program.channels(layout, graph, bound.core.labels)
            times = bound.estimate(state)
            result.update(ranks_ms=times, estimated_ms=max(times), **bound.evidence(state))
            if bound.method == "approximate":
                result["recommendations"] = recommendations.recommend(layout, result["lowering"])
        except MissingPrice as exc:
            result.update(estimated_ms=None, reasons=list(exc.args), tasks=queue.add(layout, exc))
        return result

    def plan(self, steps, *, engine_state="fresh", inspect=False):
        """Preflight an ordered simulation without a reference, profiler or target clocks."""
        if not steps:
            raise ValueError("Supply at least one scheduled step.")
        queue = CalibrationQueue(self.body["domain"])
        history = SubmissionHistory(engine_state)
        recommendations = CalibrationQueue(self.body["domain"])
        output = [self._plan_step(item, history, queue, recommendations, inspect) for item in steps]
        return dict(
            completion="Incomplete" if queue.tasks else "Complete",
            calibration=queue.report(),
            **({"recommendations": recommendations.report()} if self.allow_approximation else {}),
            steps=output,
            estimated_ms=None if queue.tasks else sum(row["estimated_ms"] for row in output),
        )

    def plan_admissions(
        self, prompt_tokens, *, waves=None, max_decode_gap=0, max_prefixes=1024, engine_state="fresh", inspect=False
    ):
        """Check alternative arrivals without adding mutually exclusive GPU times."""
        if self.body["domain"].get("dp", 1) != 1:
            raise ValueError("Supply joint scheduler steps for multiple replicas.")
        prefixes = admission_prefixes(prompt_tokens, waves, max_decode_gap=max_decode_gap, max_prefixes=max_prefixes)
        queue = CalibrationQueue(self.body["domain"])
        recommendations = CalibrationQueue(self.body["domain"])
        histories = {(): SubmissionHistory(engine_state)}
        output = []
        for path, rows in prefixes.items():
            history = histories[path[:-1]].copy()
            item = dict(layout=rows)
            result = self._plan_step(item, history, queue, recommendations, inspect, width=len(prompt_tokens))
            histories[path] = history
            output.append(dict(waves=list(path), **result))
        report = dict(
            completion="Incomplete" if queue.tasks else "Complete",
            scope="whole_prompt_admissions",
            max_decode_gap=max_decode_gap if waves is None else None,
            paths=sum(sum(path) == len(prompt_tokens) for path in prefixes),
            calibration=dict(queue.report(), admissions=queue.admission_plan(prompt_tokens, output)),
            steps=output,
            estimated_ms=None,
        )
        if self.allow_approximation:
            report["recommendations"] = dict(
                recommendations.report(),
                admissions=recommendations.admission_plan(prompt_tokens, output, field="recommendations"),
            )
        return report

    def resolve_rows(self, rank):
        return self.guards.resolve(rank)

    def resolve(self, phase, n, tokens):
        return self.guards.known(phase, n, tokens)

    def predict_layout(self, layout, *, width=None, history=None, routes=None):
        bound = self.bind(layout, width=width)
        if routes is not None and bound.method in ("generated", "approximate"):
            raise MissingPrice("Generated regions support only empirical expert routing.")
        current = history or self.history
        trial = current.copy()
        state = trial.advance(layout.dispatch)
        values = bound.estimate(state, routes)
        current.seen = trial.seen
        if bound.method == "approximate":
            current.approximated |= {layout.dispatch}
        return values

    def distributed_step(self, requests, routes=None, *, deployment=None, dispatch=None, history=None, width=None):
        domain = self.body["domain"]
        if deployment is not None and deployment != domain["config"]:
            raise ValueError("Checkpoint mismatch.")
        size = world_size(domain)
        if set(requests) != {str(r) for r in range(size)}:
            raise ValueError("Missing rank layouts.")
        if domain.get("dp", 1) > 1:
            if not isinstance(dispatch, dict) or set(dispatch) != set(requests):
                raise ValueError("Supply the joint backend dispatch.")
            rows = [
                dict(layout=requests[str(r)], dispatch=dispatch[str(r)], dummy=not requests[str(r)])
                for r in range(size)
            ]
            step = joint_step(rows, domain)
        else:
            rows = requests["0"]
            if any(row != rows for row in requests.values()):
                raise ValueError("Inconsistent TP request layout.")
            if dispatch is None:
                total = sum(q for _, _, q in rows)
                rank = RankLayout.from_step(dict(layout=rows, dispatch=["unresolved", total]))
                dispatch = self.resolve_rows(rank)
            step = dict(layout=rows, dispatch=dispatch)
        layout = StepLayout.from_step(step, domain["tp"])
        estimates = self.predict_layout(layout, history=history, routes=routes, width=width)
        return max(estimates), dict(enumerate(estimates))

    def predict(self, workload, *, history=None):
        """Use compact features only when they resolve to a single calibrated layout."""
        if not workload.n_tokens:
            return 0.0
        if self.body["domain"].get("dp", 1) > 1:
            raise ValueError("Supply per replica layouts to distributed_step.")
        n, total = workload.request_count, int(workload.n_tokens)
        mode, padded = self.resolve(workload.phase, n, total)

        def compatible(layout):
            if workload.phase == "decode":
                return True
            observed = compact(layout.ranks[0].rows)
            return (
                observed.sum_l2 == workload.sum_l2
                and observed.prefill_ctx == workload.prefill_ctx
                and observed.prefill_work == workload.prefill_work
            )

        matches = [
            signature
            for signature, layout in self.descriptors.items()
            if layout.features[:5] == (mode, workload.phase, padded, n, total)
            and layout.ranks[0].prefill_count == workload.prefill_reqs
            and compatible(layout)
        ]
        if len(matches) != 1:
            raise MissingPrice("Compact inputs cannot determine the request layout. Supply a StepLayout.")
        candidates = self.index[matches[0]]
        index = self.choose(candidates, n)
        logits = candidates[index].ranks[0].logit_rows
        return self.panels[index].predict(workload, history=history or self.history, logits=logits)
