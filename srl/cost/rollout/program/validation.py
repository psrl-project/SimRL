"""Score a supplied trajectory and report coverage independently of observed times."""

from collections import Counter, defaultdict
from pathlib import Path

from srl.cost.graph.evidence import read

from .calibration import collect_graphs
from .capture import bucket, features, input_ids, inventory, rank_times, trajectory, wall_time_ms
from .coverage import AmbiguousImplementation, MissingGraph, MissingPrice
from .layout import StepLayout
from .lower.bank import load_orders, load_rows
from .pricing import WorkloadPrices
from .replica_steps import report_rounds, withhold_partial_total, world_size
from .submission import SubmissionHistory, price_state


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
    allow_approximation=False,
):
    from .coverage import CalibrationQueue
    from .fit import SCHEMA
    from .runtime import ParameterizedRolloutProgram

    program = None
    if artifact["schema"] == SCHEMA:
        program = ParameterizedRolloutProgram(artifact, allow_approximation=allow_approximation)
    elif allow_approximation:
        raise ValueError("Approximate lowering requires a parameterized rollout program.")
    base = program.panels[0] if program else WorkloadPrices(artifact)
    queue = CalibrationQueue(base.body["domain"])
    recommendations = CalibrationQueue(base.body["domain"])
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
        load_orders(model.templates, witness["graphs"], sealed=True)
        model.rows.update(load_rows(model.templates, witness))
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
                    if binding.method in ("generated", "approximate"):
                        generated[binding.source] = model.body["lowering"]
                        if supplied is not None and base.bank.get("experts"):
                            raise MissingPrice("Explicit route evidence required for generated MoE costs.")
                    if binding.method == "approximate":
                        recommendations.recommend(layout, model.body["lowering"])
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
                category = "missing_graph_steps" if isinstance(e, MissingGraph) else "missing_price_steps"
                status[category] += 1
                if isinstance(e, AmbiguousImplementation):
                    status["ambiguous_implementation_steps"] += 1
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
            actual = wall_time_ms(read(folder / "wall.json"))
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
                **({"recommendations": recommendations.report()} if allow_approximation else {}),
            )
            if program
            else {}
        ),
        rejected_witness_samples=witness["rejected"] if witness else [],
    )
