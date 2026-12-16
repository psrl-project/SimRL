"""Read clean timing windows and estimate first-visit corrections for training shapes."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import median

from srl.cost.graph.evidence import digest

from .blocks import schedule, validate_sample
from .layout import StepLayout
from .pipeline.capture import align_pipeline
from .record import check_environment, read


def clean_samples(path: Path, config: dict, replicas: tuple[int, ...], ranks):
    records = [read(path / f"windows-{r}.json") for r in range(len(replicas))]
    if len(list(path.glob("windows-*.json"))) != len(replicas) or any(
        row["rank"] != r
        or not row.get("post_update_binding")
        or (config.get("pp", 1) > 1 and row.get("pipeline_binding") != 1)
        for r, row in enumerate(records)
    ):
        raise ValueError("Incomplete clean timing inventory.")
    skip = config["warmup"]
    for rows in zip(*(record["steps"][skip:] for record in records), strict=True):
        layout = StepLayout.bind([r["layout"] for r in rows], config, replicas)
        if layout.count != config["num_microbatches"]:
            raise ValueError("Independent intervals have the wrong accumulation count.")
        align_pipeline(rows, ranks, layout)
        validate_sample(rows, len(replicas), layout.count, pipeline=config.get("pp", 1) > 1)
        yield layout, rows


def window_seconds(w):
    return 0.001 * (w["local_ms"] + sum(part["local_ms"] + part["collective_ms"] for part in w["pieces"]))


def sample_owners(layout):
    return {s for rank in layout.ranks for mb in rank["microbatches"] for s in mb["samples"]}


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
    for layout, rows in clean_samples(timing, config, program.replicas, program.ranks):
        owners = sample_owners(layout)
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
            first.setdefault(key, block.index)
            if first[key] == block.index:
                durations[key].append(max(window_seconds(row["windows"][j]) for row in rows))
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
