"""Assemble compatible price panels into a parameterized rollout program."""

from pathlib import Path

from srl.cost.graph.evidence import digest, read

from .capture import input_ids, inventory, trajectory
from .layout import RankLayout, StepLayout
from .lower.bank import load_orders
from .lower.projections import index_projections
from .lower.topology import ScheduleTemplates
from .model import ModelProgram
from .pricing import WorkloadPrices
from .replay_pricing import independent_windows, refine_replay
from .replica_steps import world_size
from .submission import add_startups

SCHEMA = "workload.program.v4"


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
    from .runtime import ParameterizedRolloutProgram

    old = ParameterizedRolloutProgram(artifact)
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
        prior_graphs=body["graphs"],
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


def assemble(program, panels, *, projections=(), measurements=None, startups=(), prior_runs=None, prior_graphs=None):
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
    graphs = {mode: dict(records) for mode, records in (prior_graphs or {}).items()}
    templates = ScheduleTemplates()
    load_orders(templates, graphs)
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
        model = WorkloadPrices(artifact, templates=templates)
        coverage.update(program.validate(model))
        # Keep one deployment library even when a new measurement panel adds more shapes.
        bank = dict(body["bank"])
        for mode, records in bank.pop("graphs", {}).items():
            graphs.setdefault(mode, {}).update(records)
        scoped = dict(body, bank=bank)
        identity = digest(scoped)
        if identity in seen:
            raise ValueError("Duplicate calibration panel.")
        seen.add(identity)
        item["prices"] = dict(artifact, body=scoped, sha256=identity)
        _update_replay(model, item, measurements, prior_runs)
        checked = set()
        for guard in item["guards"]:
            layout = restore(guard)
            program.bind(layout)
            for _, row_key in model.bank["variants"][layout.dispatch]:
                key = (row_key, tuple(r.padded for r in layout.ranks))
                if key not in checked:
                    program.channels(layout, model.rows[row_key], model.labels)
                    checked.add(key)
        calibration.update(body["calibration_prompts"])
    body = dict(
        domain=first["domain"],
        calibration_prompts=sorted(calibration),
        panels=panels,
        graphs=graphs,
        fx=program.ranks,
        summary=program.summary(),
        coverage=coverage,
        policy=policy,
        projections=projections,
        measurements=measurements,
    )
    artifact = dict(schema=SCHEMA, body=body, sha256=digest(body))
    return add_startups(artifact, startups) if startups else artifact
