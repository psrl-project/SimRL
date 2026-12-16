"""Fill declared holes without changing a previously published program or its covered columns."""

from __future__ import annotations

import copy
import math
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

from srl.cost.graph import StreamScheduler

from .blocks import schedule
from .calibration import clean_samples, sample_owners, window_seconds
from .pipeline import pricing as pipeline_prices
from .pricing import _coordinate, _segments, request
from .record import check_environment, check_optimizer_host, shapes_for


def add_boundaries(program, requests: list[dict], directory: Path):
    """Extend requested compute or P2P anchors from an independent timing run."""
    check_environment(directory, program.ranks)
    keys = {b.unit for b in schedule(program.config["num_microbatches"]) if b.variable}
    needed = set()
    links = {}
    for query in requests:
        if query["kind"] == "pipeline":
            if not program.pipeline or query["identity"] != program.identity:
                raise ValueError("Invalid requested pipeline deployment.")
            if query.get("reason") == "unobserved_exchange":
                raise ValueError("Calibrate a pipeline schedule that includes the requested exchange.")
            links[query["id"]] = query
            needed.add(query["id"])
            continue
        if query["kind"] != "calibration":
            continue
        key = query["block"]
        if key not in keys or query["identity"] != program.identity:
            raise ValueError("Invalid requested training block or identity.")
        if program.surfaces[key].matching(query["geometry"], micro=query.get("micro")) is None:
            raise ValueError("Boundary calibration needs evidence for this packing and microbatch position.")
        needed.add((key, _segments(query["geometry"]), query.get("micro")))
    if not needed:
        raise ValueError("The request contains no new boundary prices.")
    data = copy.deepcopy(program.data)
    affected = set()
    used = set()
    blocks = schedule(program.config["num_microbatches"])
    plan = program._plan(program.config["num_microbatches"])
    for j, (layout, rows) in enumerate(clean_samples(directory, program.config, program.replicas, program.ranks)):
        owners = sample_owners(layout)
        if owners & program.samples:
            raise ValueError("Supplemental measurements reused previous calibration examples.")
        if plan:
            if pipeline_prices.contract(plan, rows) != program.pipeline.links:
                raise ValueError("Supplemental measurements changed the pipeline transport.")
            for op, sample in zip(plan.exchanges, pipeline_prices.observe(plan, rows, j), strict=True):
                spec = program.pipeline.describe(op, layout)
                query = program.pipeline.gap(program.identity, op, spec)
                if query != links.get(query["id"]):
                    continue
                if program.pipeline._lookup(op, spec)[0] is not None:
                    raise ValueError("A supplemental pipeline price would replace an existing observation.")
                data["pipeline"]["samples"].append(dict(sample, source="supplement"))
                affected.add(query["id"])
                used.update(owners)
        for index, block in enumerate(blocks):
            key = block.unit
            geometry = block.geometry(layout)
            scope = (key, _segments(geometry), block.index)
            if scope not in needed:
                continue
            surface = program.surfaces[key].matching(geometry, micro=block.index)
            if surface is None:
                raise ValueError("Physical width changed during boundary calibration.")
            x = _coordinate(geometry)
            if surface.covers(geometry):
                continue
            shapes_for(program.specs[key]["axes"], geometry)
            near = min(surface.anchors, key=lambda size: abs(size - x))
            vector = surface.table.lookup(near)[j % program.trials]
            unit = program.units[key]
            graph = unit.graph
            current = StreamScheduler().schedule(graph, {n.name: v for n, v in zip(graph.nodes, vector, strict=True)})
            windows = [row["windows"][index] for row in rows]
            if plan:
                spec = program.specs[key]
                profile = pipeline_prices.StageProfile(unit, spec["lines"], spec["axes"], plan.stages, vector, current)
                values = profile.price(windows)
            else:
                elapsed = max(window_seconds(window) for window in windows)
                if not math.isfinite(elapsed) or elapsed <= 0 or current.total_s <= 0:
                    raise ValueError("Invalid supplemental duration.")
                values = vector * (elapsed / current.total_s)
            sample = dict(
                step=j,
                geometry=geometry,
                seconds=values.tolist(),
                source="supplement",
                distribution_anchor=near,
            )
            sample["micro"] = block.index
            data["prices"][key]["samples"].append(sample)
            affected.add(scope)
            used.update(owners)
    if needed != affected:
        raise ValueError("No new observations for a requested boundary.")
    data["samples"] = sorted(program.samples | used)
    return type(program)(data)


def _matches(row, query):
    return (
        _coordinate(row["geometry"]) == query["anchor"]
        and _segments(row["geometry"]) == tuple(query["segments"])
        and row["micro"] == query.get("micro")
    )


def probe_manifest(program, gaps):
    """Deduplicate equivalent physical operations while retaining all of their graph consumers."""
    specs = {}
    consumers = defaultdict(list)
    for gap in gaps:
        if gap["identity"] != program.identity or gap["kind"] not in ("collective", "operator"):
            raise ValueError("An independent price probe requires a matching missing operation.")
        key = gap["block"]
        description = program.data["prices"][key]
        index = description["names"].index(gap["name"])
        slot = program.units[key].slots[index]
        if slot is None:
            raise ValueError("A dependency marker does not need a price.")
        scope = dict(anchor=gap["anchor"], segments=gap["segments"], micro=gap.get("micro"))
        samples = [row for row in description["samples"] if _matches(row, gap)]
        if not samples or not any(row["seconds"][index] is None for row in samples):
            raise ValueError("The requested operation already has a price or the anchor is absent.")
        spec = program.specs[key]
        r, i = slot.sources[0]
        tag = spec["lines"][r][i]
        if len(slot.sources) > 1:
            call = tag["collective"]
            if call["op"] not in ("all_reduce", "all_gather_into_tensor", "reduce_scatter_tensor"):
                raise ValueError("The missing communication needs a native payload probe.")
            shapes = [shapes_for(spec["axes"], s["geometry"])[f"{r}/{i}"] for s in samples]
            if any(shape != shapes[0] for shape in shapes):
                raise ValueError("The requested point spans incompatible tensor extents.")
            item = request(program.identity, "collective", call=call, shape=shapes[0])
        else:
            item = request(program.identity, "operator", block=key, name=gap["name"], rank=r, **scope)
        specs[item["id"]] = item
        consumers[item["id"]].append(dict(block=key, index=index, **scope))
    first = program.ranks[0]
    return dict(
        identity=program.identity,
        world=len(program.ranks),
        device=first["device"],
        torch_version=first["torch_version"],
        cuda=first["cuda"],
        probes=list(specs.values()),
        consumers=dict(consumers),
    )


def fill_probes(program, gaps, evidence):
    """Use simultaneous rank observations, once per collective. Never overwrite an existing price."""
    manifest = probe_manifest(program, gaps)
    if manifest != evidence["manifest"] or set(evidence["samples"]) != set(manifest["consumers"]):
        raise ValueError("Price evidence has a different deployment, request or consumer inventory.")
    data = copy.deepcopy(program.data)
    for probe in manifest["probes"]:
        group = probe["call"]["members"] if probe["kind"] == "collective" else [probe["rank"]]
        trials = evidence["samples"][probe["id"]]
        if not trials or any(len(t) != len(group) or any(not math.isfinite(x) or x <= 0 for x in t) for t in trials):
            raise ValueError("An independent probe omitted a rank or has an invalid duration.")
        for item in manifest["consumers"][probe["id"]]:
            j = 0
            for row in data["prices"][item["block"]]["samples"]:
                if not _matches(row, item) or row["seconds"][item["index"]] is not None:
                    continue
                row["seconds"][item["index"]] = float(np.min(trials[j % len(trials)]))
                j += 1
    return type(program)(data)


def validate_offload_probes(ranks: list[dict], probes: list[dict], trials: int) -> None:
    """Check simultaneous rank ownership on both publication and loading."""
    if not probes or len(probes) != len(ranks):
        raise ValueError("Supply one native optimizer bucket probe per rank.")
    first = probes[0]
    for r, (rank, row) in enumerate(zip(ranks, probes, strict=True)):
        check_optimizer_host(rank, row.get("host"))
        if (
            row.get("rank") != r
            or row.get("world") != len(ranks)
            or not row.get("cohort")
            or row.get("gradient_dtype") not in ("float32", "bfloat16", "float16")
            or row.get("samples") != trials
            or any(row[k] != first[k] for k in ("cohort", "gradient_dtype"))
        ):
            raise ValueError("Optimizer samples must come from the same joint probe in rank order.")


def validate_offload_prices(data, trials):
    """Validate each original cohort before using a refreshed or interpolated price table."""
    if "offload_probes" not in data and "width_offload_probes" not in data:
        return
    if len(data["prices"]["update"]["samples"]) != trials:
        raise ValueError("Optimizer trials differ from the training schedule.")
    if "width_offload_probes" not in data:
        return validate_offload_probes(data["ranks"], data["offload_probes"], trials)
    groups = data["width_offload_probes"]
    sources = data.get("width_sources", [])
    if (
        "offload_probes" in data
        or len(sources) != 2
        or len(groups) != 2
        or not any(groups)
        or 2 * max(s["trials"] for s in sources) != trials
    ):
        raise ValueError("Optimizer probes do not match the two source widths.")
    dtypes = set()
    for source, probes in zip(sources, groups, strict=True):
        if probes is not None:
            validate_offload_probes(data["ranks"], probes, source["trials"])
            dtypes.add(probes[0]["gradient_dtype"])
    if len(dtypes) != 1:
        raise ValueError("Optimizer gradient types differ between widths.")


def price_offload(program, evidence: list[dict]):
    """Refresh CPU and transfer columns under the calibrated host placement."""
    provenance = [
        dict(
            rank=row["rank"],
            host=copy.deepcopy(row.get("host")),
            world=row.get("world"),
            cohort=row.get("cohort"),
            gradient_dtype=row["gradient_dtype"],
            samples=len(row["samples"]),
        )
        for row in evidence
    ]
    validate_offload_probes(program.ranks, provenance, program.trials)
    data = copy.deepcopy(program.data)
    unit = program.units["update"]
    samples = data["prices"]["update"]["samples"]
    for r, row in enumerate(evidence):
        if row["identity"] != program.identity or row["placement"] != program.ranks[r]["placement"]:
            raise ValueError("The optimizer probe and requested host placement do not match.")
        columns = {
            slot.offload: i
            for i, slot in enumerate(unit.slots)
            if slot and slot.offload and slot.sources[0][0] == r and "/gpu/" not in slot.offload
        }
        if not columns or any(
            set(obs) != set(columns) or any(not math.isfinite(t) or t <= 0 for t in obs.values())
            for obs in row["samples"]
        ):
            raise ValueError("An optimizer probe omitted or duplicated a required transfer or update.")
        for sample, measured in zip(samples, row["samples"], strict=True):
            for key, index in columns.items():
                sample["seconds"][index] = measured[key]
        provenance[r]["columns"] = sorted(columns)
    data.pop("width_offload_probes", None)
    data["offload_probes"] = provenance
    if any(len(p["host"]["cpu_nodes"]) > 1 for p in provenance):
        warnings.warn(
            "Optimizer workers can migrate across NUMA nodes. For reproducible pricing, bind each worker "
            "to its GPU's NUMA node during calibration, probing and training.",
            RuntimeWarning,
            stacklevel=2,
        )
    return type(program)(data)
