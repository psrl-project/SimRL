"""Bind a scheduler step to a coherent set of independently calibrated physical regions."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from srl.cost.graph.evidence import digest, read

from .compiled_model import CompiledInference, compact
from .model_program import ModelProgram
from .replay_pricing import independent_windows, refine_replay
from .replay_schedule import RepeatedReplay
from .replica_steps import dispatch_key as graph_dispatch
from .replica_steps import joint_step, world_size
from .submission_cadence import SubmissionHistory, add_startups, price_state
from .workload_cost import MissingGraph, MissingPrice, WorkloadPrices, input_ids, inventory, trajectory
from .workload_gaps import CalibrationQueue, NeedCalibration, request
from .workload_layout import RankLayout, StepLayout, admission_prefixes
from .workload_lowering import index_projections, lower

SCHEMA = "workload.program.v1"


@dataclass(frozen=True)
class BoundStep:
    """Keep graph selection identical for the fast scheduler and the explicit DAG."""

    core: WorkloadPrices
    x: tuple
    source: str
    method: str
    replay: RepeatedReplay | None = None

    def evidence(self, regime, routes=None):
        graph, values = self.core._priced_nodes(self.x, routes=routes)
        key = self.core.graph_keys[id(graph)]
        dispatch = graph_dispatch(self.x)
        price_book = self.core.body
        return dict(
            graph=key,
            source=self.source,
            method=self.method,
            nodes=len(graph["nodes"]),
            participants=len(graph["ends"]),
            priced_slots=len(values),
            collectives=sum(len(prices) > 1 for _, prices in graph["nodes"]),
            replay=price_book.get("replay", {}).get(dispatch, {}).get(key),
            submission=price_state(price_book.get("submission", {}), dispatch, regime),
            lowering=price_book.get("lowering"),
        )

    def estimate(self, regime, routes=None):
        if self.replay is not None and regime == "repeated" and routes is None:
            times = self.replay.estimate(self.x)
            if times is not None:
                return times
        return self.core.estimate(self.x, routes=routes, regime=regime)

    def execution_graph(self, regime, routes=None):
        return self.core.execution_graph(self.x, routes=routes, regime=regime)


def _calibration_layouts(folder: Path, domain: dict, *, samples: bool):
    record = inventory(folder)
    if record["domain"] != domain or record["sampled"] != samples:
        raise ValueError(f"Invalid calibration source at {folder!r}.")
    layouts = {}
    widths = set()
    for call in record["calls"]:
        widths.add(len(call["requests"]))
        for step in trajectory(folder / call["folder"], domain).values():
            if samples and not step["sample"]:
                continue
            layout = StepLayout.from_step(step, domain["tp"])
            layouts.setdefault(layout.signature, layout)
    return layouts, sorted(widths), input_ids(record)


def describe(layout):
    return dict(
        ranks=[
            dict(dispatch=[r.mode, r.padded], layout=r.rows, dummy=r.idle, logits_tokens=r.logit_rows)
            for r in layout.ranks
        ],
        representatives=layout.representatives,
    )


def restore(item):
    return StepLayout(tuple(RankLayout.from_step(r) for r in item["ranks"]), tuple(item["representatives"]))


def panel(folder: Path):
    """
    Index layouts common to the clean and instrumented calibration passes.

    A complete launch sequence, replay price, route ensemble and per rank submission
    samples stay in their originating panel even when several panels share a dispatch.
    """
    artifact = read(folder / "prices.json")
    model = WorkloadPrices(artifact)
    domain = model.body["domain"]
    if model.bank.get("rejected"):
        raise ValueError("Rejected device activities prevent publishing this panel.")
    clean, widths, prompts = _calibration_layouts(folder / "clean", domain, samples=False)
    observed, _, sampled = _calibration_layouts(folder / "kernels", domain, samples=True)
    if not prompts.union(sampled) <= set(model.body["calibration_prompts"]):
        raise ValueError("Calibration prompt provenance does not match the price table.")
    guards = [
        describe(layout)
        for key, layout in observed.items()
        if key in clean and layout.dispatch in model.bank["variants"]
    ]
    if not guards:
        raise ValueError(f"No verified shapes in {folder!r}.")
    policies = [folder / "kernels" / f"dispatch-rank{r}.json" for r in range(world_size(domain))]
    result = dict(prices=artifact, widths=widths, guards=guards)
    if any(path.is_file() for path in policies):
        if not all(path.is_file() for path in policies):
            raise ValueError("Partial backend dispatch policy.")
        result["policy"] = [read(path) for path in policies]
    return result


def build(roots, *, projections=(), replays=(), startups=()):
    roots = list(roots)
    if not roots:
        raise ValueError("Supply independent calibration directories.")
    items = [panel(root) for root in roots]
    domain = items[0]["prices"]["body"]["domain"]
    program = ModelProgram.capture(roots[0] / "kernels", domain)
    for item, root in zip(items, roots, strict=True):
        item["fx"] = _program_identity(root, domain, program)
    measurements = independent_windows(list(replays), domain)
    return assemble(program, items, projections=projections, measurements=measurements, startups=startups)


def _program_identity(root, domain, program):
    other = ModelProgram.capture(root / "kernels", domain)
    if digest(other.ranks) != digest(program.ranks):
        raise ValueError("Incompatible FX interfaces, states or partition ownership.")
    return digest(other.ranks)


def extend(artifact, roots=(), *, projections=(), replays=(), startups=()):
    """Extend a sealed program. Never read or mutate the original capture directories."""
    old = GraphProgram(artifact)
    body, program = old.body, old.program
    domain = body["domain"]
    panels = list(body["panels"])
    for root in roots:
        item = panel(root)
        item["fx"] = _program_identity(root, domain, program)
        panels.append(item)
    prior = body["measurements"]
    additions = independent_windows(list(replays), domain)
    runs = {d: list(rows) for d, rows in prior["runs"].items()}
    for dispatch, records in additions["runs"].items():
        known = {r["source"] for r in runs.get(dispatch, [])}
        runs.setdefault(dispatch, []).extend(r for r in records if r["source"] not in known)
    measurements = dict(runs=runs, prompts=sorted(set(additions["prompts"]).union(prior["prompts"])))
    return assemble(
        program,
        panels,
        projections=[*body["projections"], *projections],
        measurements=measurements,
        startups=startups,
        prior_runs=prior["runs"],
    )


def _update_replay(model, item, measurements, prior_runs):
    """Revisit a sealed replay adjustment only when its dispatch has new evidence."""
    if prior_runs is None or "replay" not in item:
        item["replay"], item["replay_validation"] = refine_replay(model, measurements)
        return
    changed = {d: rows for d, rows in measurements["runs"].items() if prior_runs.get(d) != rows}
    if not changed:
        return
    fits, decisions = refine_replay(model, dict(runs=changed))
    prices = dict(item["replay"])
    for dispatch, report in decisions.items():
        if report["decision"] == "keep_panel":
            prices.pop(dispatch, None)
    item["replay"] = {**prices, **fits}
    item["replay_validation"] = {**item.get("replay_validation", {}), **decisions}


def assemble(program, panels, *, projections=(), measurements=None, startups=(), prior_runs=None):
    """
    Build an immutable deployment index from calibration data only.

    Panel order is the priority for repeated measurements at the same width.
    """
    panels = [dict(p) for p in panels]
    if not panels:
        raise ValueError("A program requires calibration panels.")
    first = panels[0]["prices"]["body"]
    projections = list(projections)
    index_projections(first["domain"], projections)
    measurements = measurements or dict(runs={}, prompts=[])
    calibration = set(measurements["prompts"])
    fx = digest(program.ranks)
    seen = set()
    coverage = {}
    policy = None
    for item in panels:
        if item.get("fx", fx) != fx:
            raise ValueError("Incompatible model program.")
        if "policy" in item:
            if policy is not None and policy != item["policy"]:
                raise ValueError("Incompatible backend capture or padding policy.")
            policy = item["policy"]
        artifact = item["prices"]
        body = artifact["body"]
        if body["domain"] != first["domain"]:
            raise ValueError("Compiler, checkpoint, backend or rank deployment changed.")
        if (
            body.get("binding_version") != first.get("binding_version")
            or ("submission" in body) != ("submission" in first)
            or body.get("submission", {}).get("lifecycle") != first.get("submission", {}).get("lifecycle")
            or bool(body["bank"].get("experts")) != bool(first["bank"].get("experts"))
        ):
            raise ValueError("Incompatible graph bindings, submission lifecycle or expert coverage.")
        if artifact["sha256"] in seen:
            raise ValueError("Duplicate calibration panel.")
        seen.add(artifact["sha256"])
        model = WorkloadPrices(artifact)
        coverage.update(program.validate(body["bank"]))
        _update_replay(model, item, measurements, prior_runs)
        checked = set()
        for guard in item["guards"]:
            layout = restore(guard)
            program.bind(layout)
            for _, graph_key in model.bank["variants"][layout.dispatch]:
                key = (graph_key, tuple(r.padded for r in layout.ranks))
                if key not in checked:
                    program.channels(layout, model.graphs[graph_key], model.labels)
                    checked.add(key)
        calibration.update(body["calibration_prompts"])
    body = dict(
        domain=first["domain"],
        calibration_prompts=sorted(calibration),
        panels=panels,
        fx=program.ranks,
        summary=program.summary(),
        coverage=coverage,
        policy=policy,
        projections=projections,
        measurements=measurements,
    )
    artifact = dict(schema=SCHEMA, body=body, sha256=digest(body))
    return add_startups(artifact, startups) if startups else artifact


class GraphProgram(CompiledInference):
    """One inference program with independently scoped measurements for each deployment."""

    def __init__(self, artifact):
        if artifact["schema"] != SCHEMA or digest(artifact["body"]) != artifact["sha256"]:
            raise ValueError("Corrupt graph program.")
        super().__init__(artifact["body"])

    def _build_runtime(self):
        body = self.body
        self.program = ModelProgram(body["fx"])
        self.projections = index_projections(body["domain"], body["projections"])
        self._lower = lru_cache(maxsize=32)(lambda item, width: lower(self, item, width))
        self.panels = []
        self.index = defaultdict(list)
        self.dispatches = defaultdict(set)
        self.descriptors = {}
        for i, item in enumerate(body["panels"]):
            model = WorkloadPrices(item["prices"])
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
                self.index[layout.signature].append(i)
                self.descriptors[layout.signature] = layout
                mode, phase, padded, n, actual = layout.features[:5]
                self.dispatches[phase, n, actual].add((mode, padded))
        self.replays = [RepeatedReplay(model) for model in self.panels]
        if not self.index:
            raise ValueError("Unbound program.")

    def scheduled_time(self, requests, history):
        """Return seconds and the next history, leaving speculative calls side-effect free."""
        if not requests:
            return 0.0, history
        rows = tuple((c, p, q) for _, c, p, q in requests)
        total = sum(q for _, _, q in rows)
        rank = RankLayout("unresolved", total, rows)
        mode, padded = self.resolve_rows(rank)
        local = RankLayout(mode, padded, rows, tuple(rid for rid, *_ in requests))
        layout = StepLayout((local,) * self.body["domain"]["tp"])
        after = history.copy()
        times = self.predict_layout(layout, history=after)
        return max(times) * 1e-3, after

    def source(self, index):
        return self.body["panels"][index]["prices"]["sha256"]

    def check_checkpoint(self, checkpoint):
        self.panels[0].check_checkpoint(checkpoint)

    def choose(self, indices, width):
        return min(indices, key=lambda j: (width not in self.body["panels"][j]["widths"], j))

    def bind(self, layout: StepLayout, *, width=None):
        if len(layout.ranks) != world_size(self.body["domain"]):
            raise ValueError("Layout does not cover the deployment.")
        try:
            self.program.bind(layout)
        except ValueError as exc:
            raise NeedCalibration(str(exc), [request("semantics", reason=str(exc))]) from exc
        indices = self.index.get(layout.signature)
        if not indices:
            try:
                core = self._lower(layout, width)
            except MissingPrice:
                raise
            except ValueError as exc:
                raise NeedCalibration(str(exc), [request("implementation", reason=str(exc))]) from exc
            return BoundStep(core, layout.features, core.body["lowering"]["graph"], "generated")
        index = self.choose(indices, width)
        method = "exact" if width is None or width in self.body["panels"][index]["widths"] else "shared"
        return BoundStep(self.panels[index], layout.features, self.source(index), method, self.replays[index])

    def _plan_step(self, item, history, queue, inspect, width=None):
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
        except MissingPrice as exc:
            result.update(estimated_ms=None, reasons=list(exc.args), tasks=queue.add(layout, exc))
        return result

    def plan(self, steps, *, engine_state="fresh", inspect=False):
        """Preflight an ordered simulation without a reference, profiler or target clocks."""
        if not steps:
            raise ValueError("Supply at least one scheduled step.")
        queue = CalibrationQueue(self.body["domain"])
        history = SubmissionHistory(engine_state)
        output = [self._plan_step(item, history, queue, inspect) for item in steps]
        return dict(
            completion="Incomplete" if queue.tasks else "Complete",
            calibration=queue.report(),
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
        histories = {(): SubmissionHistory(engine_state)}
        output = []
        for path, rows in prefixes.items():
            history = histories[path[:-1]].copy()
            item = dict(layout=rows)
            result = self._plan_step(item, history, queue, inspect, width=len(prompt_tokens))
            histories[path] = history
            output.append(dict(waves=list(path), **result))
        return dict(
            completion="Incomplete" if queue.tasks else "Complete",
            scope="whole_prompt_admissions",
            max_decode_gap=max_decode_gap if waves is None else None,
            paths=sum(sum(path) == len(prompt_tokens) for path in prefixes),
            calibration=dict(queue.report(), admissions=queue.admission_plan(prompt_tokens, output)),
            steps=output,
            estimated_ms=None,
        )

    def resolve_rows(self, rank):
        policy = self.body["policy"]
        if policy is None:
            return self.resolve(rank.phase, len(rank.rows), rank.tokens)
        decisions = {rank.dispatch(table) for table in policy}
        if len(decisions) != 1:
            raise MissingGraph("Backend participants disagree on dispatch.")
        return decisions.pop()

    def resolve(self, phase, n, tokens):
        choices = self.dispatches.get((phase, n, tokens), set())
        if len(choices) != 1:
            raise MissingGraph(f"Supply the backend dispatch for {phase}/{n}/{tokens}.")
        return next(iter(choices))

    def predict_layout(self, layout, *, width=None, history=None, routes=None):
        bound = self.bind(layout, width=width)
        if routes is not None and bound.method == "generated":
            raise MissingPrice("Generated regions support only empirical expert routing.")
        current = history or self.history
        trial = current.copy()
        state = trial.advance(layout.dispatch)
        values = bound.estimate(state, routes)
        current.seen = trial.seen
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
        model = self.panels[self.choose(self.index[matches[0]], n)]
        return model.predict(workload, history=history or self.history)
