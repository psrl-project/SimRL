"""Measure a new shape's first-use premium from a disjoint ordered panel."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import median

from srl.cost.graph.evidence import digest

from .blocks import schedule
from .fit import _clean_samples, _duration, _owners
from .record import check_environment, read


def shape_key(micros):
    """Track a physical launch shape independently of sample IDs and padding content."""
    return digest([(m["token_rows"], m["attention_lengths"]) for m in micros])


def first_visits(program, timing: Path):
    """Compare a shape's initial visit with its steady repeats at the same schedule position."""
    check_environment(timing, program.ranks)
    config = program.config
    warm = read(timing / "windows-0.json")["steps"][: config["warmup"]]
    ranks = [read(timing / f"windows-{r}.json")["steps"][: len(warm)] for r in range(len(program.ranks))]
    warmed = set()
    for rows in zip(*ranks, strict=True):
        layout = program.bind([row["layout"] for row in rows])
        warmed.update(shape_key(layout.column(i)) for i in range(layout.count))
    first = {}
    durations = defaultdict(list)
    used = set()
    for layout, rows in _clean_samples(timing, config, program.replicas):
        owners = _owners(layout)
        if owners & (program.samples | used):
            raise ValueError("First-use calibration must use separate examples.")
        used.update(owners)
        for j, block in enumerate(schedule(layout.count)):
            if not block.variable:
                continue
            shape = shape_key(layout.column(block.index))
            if shape in warmed:
                continue
            key = shape, block.phase
            first.setdefault(key, block.key)
            if first[key] == block.key:
                durations[key].append(max(_duration(row["windows"][j]) for row in rows))
    premiums = defaultdict(dict)
    for key, values in durations.items():
        if len(values) < 3:
            raise ValueError("First-use calibration requires at least two steady repeats.")
        shape, phase = key
        steady = median(values[1:])
        premiums[shape][phase] = dict(
            first_s=values[0], steady_s=steady, delta_s=max(values[0] - steady, 0.0), observations=len(values)
        )
    if not premiums or any(set(v) != {"forward", "backward"} for v in premiums.values()):
        raise ValueError("Missing independent first-use observations.")
    return type(program)(
        dict(
            program.data,
            visits=dict(warmed=sorted(warmed), premiums=dict(premiums)),
            samples=sorted(used | program.samples),
        )
    )


def add_visit(prices, nodes, phase, delta):
    """Only charge the extra launch time once, before the affected rank's first operator."""
    if isinstance(prices, tuple):
        low, high, alpha = prices
        return add_visit(low, nodes, phase, delta), add_visit(high, nodes, phase, delta), alpha
    extra = prices.copy()
    charged = set()
    for i, node in enumerate(nodes):
        if node.stream.kind == "compute" and node.stream.index not in charged:
            if node.family != phase + "_envelope":
                raise ValueError("First-use pricing needs an explicit phase start.")
            charged.add(node.stream.index)
            extra[:, i] += delta
    return extra
