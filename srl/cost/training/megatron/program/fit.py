"""Build operator price vectors from disjoint, independently measured Megatron regions."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from srl.cost.graph import StreamScheduler
from srl.cost.graph.evidence import digest

from ..route_prior import RoutePrior
from . import interfaces
from .blocks import schedule, validate_inventory
from .layout import StepLayout
from .lower import lower_fragment
from .record import axis_rules, check_environment, inventory, normalize, read, steps
from .windows import validate_sample

SCHEMA = "megatron.program.v1"


def _clean_samples(path: Path, config: dict, replicas: tuple[int, ...]):
    records = [read(path / f"windows-{r}.json") for r in range(len(replicas))]
    if len(list(path.glob("windows-*.json"))) != len(replicas) or any(
        row["rank"] != r or not row.get("post_update_binding") for r, row in enumerate(records)
    ):
        raise ValueError("Incomplete clean timing inventory.")
    skip = config["warmup"]
    for rows in zip(*(record["steps"][skip:] for record in records), strict=True):
        layout = StepLayout.bind([r["layout"] for r in rows], config, replicas)
        if layout.count != config["num_microbatches"]:
            raise ValueError("Independent intervals have the wrong accumulation count.")
        validate_sample(rows, len(replicas), layout.count)
        yield layout, rows


def _duration(w):
    return 0.001 * (w["local_ms"] + sum(part["local_ms"] + part["collective_ms"] for part in w["pieces"]))


def _owners(layout):
    return {s for rank in layout.ranks for mb in rank["microbatches"] for s in mb["samples"]}


def _coord(geometry):
    return sum(m[0] for m in geometry)


def _finish_prices(fragment, template, shape_rules, rows):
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
    return fragment.prices(lines, [])


def _fit_block(key, fragment, detailed, clean):
    """Remove hook overhead using a second pass with only nonoverlapping phase boundaries."""
    names = [n.name for n in fragment.graph.nodes]
    steady = defaultdict(list)
    owners = np.array([n.stream.index for n in fragment.graph.nodes])
    shared = np.array([bool(s and len(s.sources) > 1) for s in fragment.slots])
    for geometry, durations in detailed:
        graph = fragment.graph
        sample = StreamScheduler().schedule(graph, dict(zip(names, durations, strict=True)))
        if sample.total_s <= 0:
            raise ValueError(f"Empty calibration interval for {key!r}.")
        ends = {n.name: n.finish_s for n in sample.timings}
        rank_s = np.array([ends[name] for name in fragment.ends])
        if np.any(rank_s <= 0):
            raise ValueError("A native rank has no priced interval.")
        # Keep per-rank variation after the last join, including host optimizer and transfer tails.
        steady[_coord(geometry)].append((durations / sample.total_s, rank_s / sample.total_s))
    visits = defaultdict(int)
    prices = []
    for step, geometry, times in clean:
        anchor = min(steady, key=lambda p: abs(p - _coord(geometry)))
        profiles = steady[anchor]
        profile, rank_share = profiles[visits[anchor] % len(profiles)]
        visits[anchor] += 1
        if np.any(times < 0) or not np.isfinite(times).all() or max(times) <= 0:
            raise ValueError("Invalid clean calibration interval.")
        if key == "finish":
            values = times
        elif key == "update" or not any(n.name.startswith("join/") for n in fragment.graph.nodes):
            values = profile * np.where(shared, max(times), (times / rank_share)[owners])
        else:
            values = profile * max(times)
        prices.append(dict(step=step, geometry=geometry, seconds=values.tolist()))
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
    descriptions = {}
    fragments = {}
    axes = defaultdict(list)
    details = defaultdict(list)
    detailed = defaultdict(list)
    clean = defaultdict(list)
    prior_samples = []
    ids = set()
    tokens = []
    routed = any("experts" in layer for layer in ranks[0]["layers"])
    for layout, batch in steps(native, ranks):
        ids.update(_owners(layout))
        if routed:
            prior_samples.append([dict(layout=row["layout"], routes=row["routes"]) for row in batch])
        for j, block in enumerate(blocks):
            lines, template, shapes = normalize(block, batch, ranks, j)
            key = block.key
            if key not in descriptions:
                descriptions[key] = template
                fragments[key] = lower_fragment(block, template, ranks)
            elif descriptions[key] != template:
                raise ValueError(f"Native dependency order changed in {key!r}. Split the implementation domain.")
            geometry = block.geometry(layout)
            if geometry:
                tokens.extend(geometry)
            axes[key].append((shapes, geometry))
            details[key].append(interfaces.sample(batch, j, block, lines, geometry))
            prices = fragments[key].prices(lines, [row["offload"] for row in batch])
            detailed[key].append((geometry, prices))
    rules = {key: axis_rules(values) for key, values in axes.items()}
    timing_ids = set()
    for index, (layout, rows) in enumerate(_clean_samples(windows, cfg, replicas)):
        timing_ids.update(_owners(layout))
        for j, block in enumerate(blocks):
            times = (
                _finish_prices(fragments["finish"], descriptions["finish"], rules["finish"], rows)
                if block.key == "finish"
                else np.asarray([_duration(r["windows"][j]) for r in rows])
            )
            clean[block.key].append((index, block.geometry(layout), times))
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
        blocks={},
        prices={},
    )
    if routed:
        program["route_prior"] = RoutePrior(dict(ranks=ranks, steps=prior_samples)).freeze()
    for key, fragment in fragments.items():
        program["blocks"][key] = dict(lines=descriptions[key], axes=rules[key])
        program["blocks"][key]["interfaces"] = interfaces.derive(details[key], descriptions[key])
        program["prices"][key] = _fit_block(key, fragment, detailed[key], clean[key])
    program["identity"] = digest(dict(blocks=program["blocks"], ranks=ranks, deployment=cfg))
    return program
