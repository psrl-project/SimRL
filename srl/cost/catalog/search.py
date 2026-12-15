"""Compare complete predictions only. Histories belong to individual candidates and search calls."""

from dataclasses import asdict, replace

from srl.cost.graph.evidence import digest
from srl.cost.rollout.program.coverage import MissingPrice
from srl.cost.rollout.program.layout import RankLayout
from srl.cost.rollout.program.submission import ENGINE_STATES
from srl.cost.training.base import TrainingOutOfDomainError, TrainingParallelism, TrainingWorkload
from srl.cost.training.megatron.program.adapter import MissingTrainingPrices, ProgramLatency


def _training(library, mesh, workload, visits, width):
    if width is not None:
        if workload.rank_layouts or workload.max_tokens_per_microbatch:
            raise ValueError("A physical or packed plan already defines its own width.")
        if type(width) is not int or width < 1:
            raise ValueError("A candidate microbatch width must be a positive integer.")
        workload = replace(workload, micro_batch_size=width)
    model = ProgramLatency(library)
    try:
        result = model.result(workload, TrainingParallelism(**mesh), histories={} if visits else None)
    except MissingTrainingPrices as exc:
        return dict(status="missing", requests=exc.requests)
    except TrainingOutOfDomainError as exc:
        return dict(status="missing", requests=[dict(kind="layout", reason=str(exc))])
    details = result["coverage"]
    return dict(
        status="complete",
        total_s=result["total_s"],
        phase_max_rank_s=result["phase_max_rank_s"],
        microbatches=details["microbatches"],
        topology=details["topology"],
        schedule=details["schedule_id"],
    )


def _coordinated(program, step):
    domain = program.body["domain"]
    if "replicas" not in step or len(step["replicas"]) != domain["dp"]:
        raise ValueError("Supply one layout per replica for a distributed rollout strategy.")
    workers = sorted(domain["ranks"], key=lambda row: row["rank"])
    ranks = [step["replicas"][worker["replica"]] for worker in workers]
    pending = [
        dict(row, dummy=not row["layout"], dispatch=["unresolved", max(1, sum(q for _, _, q in row["layout"]))])
        for row in ranks
    ]
    modes = program.guards.resolve_joint([RankLayout.from_step(r) for r in pending])
    return dict(ranks=[dict(r, dispatch=mode) for r, mode in zip(pending, modes, strict=True)])


def _rollout(program, steps, engine_state):
    try:
        if program.body["domain"].get("dp", 1) > 1:
            steps = [_coordinated(program, item) for item in steps]
        result = program.plan(steps, engine_state=engine_state)
    except MissingPrice as exc:
        return dict(status="missing", requests=exc.tasks or [dict(kind="graph", reason=str(exc))])
    if result["estimated_ms"] is None:
        return dict(status="missing", requests=result["calibration"]["tasks"])
    return dict(status="complete", total_s=result["estimated_ms"] * 1e-3, steps=len(result["steps"]))


def search(catalog, names, workload, gpu_limit, engine_state, track_visits, widths):
    names = tuple(names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Choose distinct named deployments.")
    if gpu_limit is not None and (type(gpu_limit) is not int or gpu_limit < 1):
        raise ValueError("A GPU budget must be a positive integer.")
    manifests = {name: catalog._manifest(name) for name in names}
    kind = "training" if isinstance(workload, TrainingWorkload) else "rollout"
    contracts = {(m["kind"], m["model"], m["window"], m["precision"]) for m in manifests.values()}
    if len(contracts) != 1 or next(iter(contracts))[0] != kind:
        raise ValueError("Search needs the same model, timing window and precision for all candidates.")
    if kind == "rollout":
        if widths or track_visits or engine_state not in ENGINE_STATES:
            raise ValueError("Use a common rollout engine state.")
        workload = tuple(workload)
        if len({m["mesh"]["dp"] for m in manifests.values()}) > 1:
            raise ValueError("Compare different replica counts using a common admission workload.")
        if any(
            "dispatch" in step or "ranks" in step or any("dispatch" in r for r in step.get("replicas", ()))
            for step in workload
        ):
            raise ValueError("Each deployment must resolve its own dispatch from request rows.")
    elif widths and set(widths) - set(names):
        raise ValueError("Unknown candidate width override.")

    results = {}
    for name, manifest in manifests.items():
        mesh = manifest["mesh"]
        devices = mesh["tp"] * mesh["dp"] * mesh.get("pp", 1) * mesh.get("cp", 1)
        if gpu_limit is not None and devices > gpu_limit:
            detail = dict(status="infeasible", reason="gpu_limit")
        elif kind == "training":
            detail = _training(catalog.program(name), mesh, workload, track_visits, (widths or {}).get(name))
        else:
            detail = _rollout(catalog.program(name), workload, engine_state)
        results[name] = dict(mesh=mesh.copy(), devices=devices, memory="unchecked", **detail)
    complete = [n for n in names if results[n]["status"] == "complete"]
    return dict(
        version=catalog.version,
        workload=digest(workload if kind == "rollout" else asdict(workload)),
        options=dict(widths=widths, track_visits=track_visits, engine_state=engine_state, gpu_limit=gpu_limit),
        ranked=sorted(complete, key=lambda n: (results[n]["total_s"], n)),
        candidates=results,
    )
