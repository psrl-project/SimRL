"""Build operator price vectors from disjoint, independently measured Megatron regions."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from srl.cost.graph import StreamScheduler
from srl.cost.graph.evidence import digest

from . import interfaces
from .blocks import schedule, validate_inventory
from .calibration import clean_samples, sample_owners, window_seconds
from .lower import lower_unit
from .pipeline import Pipeline
from .pipeline import pricing as pipeline_prices
from .record import axis_rules, check_environment, inventory, normalize, steps
from .routing import RoutePrior

SCHEMA = "megatron.program.v2"


def calibration_identity(data: dict) -> str:
    """Scope price evidence to its original deployment and calibration layout."""
    fields = {k: data[k] for k in ("units", "ranks", "deployment")}
    if data["deployment"].get("pp", 1) > 1:
        fields["links"] = data["pipeline"]["links"]
    return digest(fields)


def _coord(geometry):
    return sum(m[0] for m in geometry)


def _finish_prices(unit, template, shape_rules, rows):
    """The final rendezvous includes peer waiting, which is already implied by its incoming edges."""
    lines = []
    for r, (line, row) in enumerate(zip(template, rows, strict=True)):
        window = row["windows"][-1]
        if len(line) != 2 * len(window["pieces"]) + 1:
            raise ValueError("Post-update launch count differs between timing and structure.")
        prices = []
        for i, call in enumerate(window["pieces"]):
            pos = 2 * i + 1
            tag = line[pos]["collective"]
            if (
                tag["asynchronous"]
                or call["shape"] != shape_rules[f"{r}/{pos}"]
                or any(call[k] != tag[k] for k in ("op", "members", "src", "dtype", "reduce_op"))
            ):
                raise ValueError("Post-update launch inventory changed during calibration.")
            prices.extend([dict(us=call["local_ms"] * 1000), dict(us=call["collective_ms"] * 1000)])
        prices.append(dict(us=window["local_ms"] * 1000))
        lines.append(prices)
    return unit.prices(lines, [])


def _fit_unit(key, unit, detailed, clean, *, pipeline=None):
    """Remove hook overhead using a second pass with only nonoverlapping phase boundaries."""
    names = [n.name for n in unit.graph.nodes]
    steady = defaultdict(lambda: defaultdict(list))
    owners = np.array([n.stream.index for n in unit.graph.nodes])
    shared = np.array([bool(s and len(s.sources) > 1) for s in unit.slots])
    for geometry, durations, micro in detailed:
        graph = unit.graph
        sample = StreamScheduler().schedule(graph, dict(zip(names, durations, strict=True)))
        if sample.total_s <= 0:
            raise ValueError(f"Empty calibration interval for {key!r}.")
        if pipeline and key != "finish":
            profile = pipeline_prices.StageProfile(unit, *pipeline, durations, sample)
            steady[micro][_coord(geometry)].append(profile)
            continue
        ends = {n.name: n.finish_s for n in sample.timings}
        rank_s = np.array([ends[name] for name in unit.ends])
        if np.any(rank_s <= 0):
            raise ValueError("A native rank has no priced interval.")
        # Keep per-rank variation after the last join, including host optimizer and transfer tails.
        steady[micro][_coord(geometry)].append((durations / sample.total_s, rank_s / sample.total_s))
    visits = defaultdict(int)
    prices = []
    for step, geometry, times, micro in clean:
        anchors = steady[micro]
        anchor = min(anchors, key=lambda p: abs(p - _coord(geometry)))
        profiles = anchors[anchor]
        source = profiles[visits[micro, anchor] % len(profiles)]
        visits[micro, anchor] += 1
        if pipeline and key != "finish":
            prices.append(dict(step=step, geometry=geometry, seconds=source.price(times).tolist(), micro=micro))
            continue
        profile, rank_share = source
        if np.any(times < 0) or not np.isfinite(times).all() or max(times) <= 0:
            raise ValueError("Invalid clean calibration interval.")
        if key == "finish":
            values = times
        elif key == "update" or not any(n.name.startswith("join/") for n in unit.graph.nodes):
            values = profile * np.where(shared, max(times), (times / rank_share)[owners])
        else:
            values = profile * max(times)
        prices.append(dict(step=step, geometry=geometry, seconds=values.tolist(), micro=micro))
    return dict(names=names, samples=prices)


def compile_program(native: Path, windows: Path, compiler: Path | None = None) -> dict:
    """
    Freeze a portable training program with per-node prices and explicit physical ownership.

    Args:
        native (Path): Independent module and collective observations.
        windows (Path): Separate timing run without the per-layer observer.
        compiler (Path | None): FX regions from a separate compiler process.
    """
    ranks = inventory(native, compiler)
    check_environment(native, ranks)
    check_environment(windows, ranks)
    cfg = ranks[0]["deployment"]
    replicas = validate_inventory(ranks, cfg)
    blocks = schedule(cfg["num_microbatches"])
    plan = Pipeline(ranks, cfg["num_microbatches"]) if cfg.get("pp", 1) > 1 else None
    links = None
    exchanges = []
    descriptions = {}
    units = {}
    axes = defaultdict(list)
    details = defaultdict(list)
    detailed = defaultdict(list)
    clean = defaultdict(list)
    prior_samples = []
    ids = set()
    tokens = []
    routed = any("experts" in layer for rank in ranks for layer in rank["layers"])
    for layout, batch in steps(native, ranks):
        if plan:
            observed = pipeline_prices.contract(plan, batch)
            if links is not None and links != observed:
                raise ValueError("The native pipeline transport changed within one program.")
            links = observed
        ids.update(sample_owners(layout))
        if routed:
            prior_samples.append([dict(layout=row["layout"], routes=row["routes"]) for row in batch])
        for j, block in enumerate(blocks):
            lines, template, shapes = normalize(block, batch, ranks, j)
            key = block.unit
            if key not in descriptions:
                descriptions[key] = template
                units[key] = lower_unit(block.phase, template, ranks)
            elif descriptions[key] != template:
                raise ValueError(f"Native dependency order changed in {key!r}. Split the implementation domain.")
            geometry = block.geometry(layout)
            if geometry:
                tokens.extend(geometry)
            axes[key].append((shapes, geometry))
            details[key].append(interfaces.sample(batch, j, block, lines, geometry))
            prices = units[key].prices(lines, [row["offload"] for row in batch])
            detailed[key].append((geometry, prices, block.index))
    rules = {key: axis_rules(values) for key, values in axes.items()}
    timing_ids = set()
    for index, (layout, rows) in enumerate(clean_samples(windows, cfg, replicas, ranks)):
        if plan:
            if pipeline_prices.contract(plan, rows) != links:
                raise ValueError("The clean pipeline transport differs from the native implementation.")
            exchanges.extend(pipeline_prices.observe(plan, rows, index))
        timing_ids.update(sample_owners(layout))
        for j, block in enumerate(blocks):
            if block.unit == "finish":
                times = _finish_prices(units["finish"], descriptions["finish"], rules["finish"], rows)
            elif plan:
                times = [row["windows"][j] for row in rows]
            else:
                times = np.asarray([window_seconds(r["windows"][j]) for r in rows])
            clean[block.unit].append((index, block.geometry(layout), times, block.index))
    if not timing_ids or ids & timing_ids:
        raise ValueError("The structure and timing calibrations require distinct input samples.")
    program = dict(
        schema=SCHEMA,
        deployment=cfg,
        ranks=ranks,
        samples=sorted(ids | timing_ids),
        policy="native_intervals",
        pricing="joint",
        geometry=tokens,
        units={},
        prices={},
    )
    if plan:
        program["pipeline"] = dict(links=links, samples=exchanges)
    if routed:
        program["route_prior"] = RoutePrior(dict(ranks=ranks, steps=prior_samples)).freeze()
    for key, unit in units.items():
        program["units"][key] = dict(lines=descriptions[key], axes=rules[key])
        program["units"][key]["interfaces"] = interfaces.derive(details[key], descriptions[key])
        state = (descriptions[key], rules[key], plan.stages) if plan else None
        program["prices"][key] = _fit_unit(key, unit, detailed[key], clean[key], pipeline=state)
    program["identity"] = calibration_identity(program)
    return program
