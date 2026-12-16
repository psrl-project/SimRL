"""Derive a missing rectangular microbatch width from compatible physical programs."""

from __future__ import annotations

import copy
import re
from collections import defaultdict
from fractions import Fraction

import numpy as np

from srl.cost.graph.evidence import digest
from srl.cost.graph.semantic.bind import exact_div

from .blocks import schedule


def singleton_signature(rows, phase, width):
    """Compare FX regions after specializing one leading symbolic batch dimension to one."""
    if any(r["writes"] or not {"value", "args", "kwargs"} <= r.keys() for r in rows):
        return None
    tensors = [r["value"] for r in rows if isinstance(r["value"], dict)]
    leading = {t["shape"][0] for t in tensors if t["shape"] and re.fullmatch(r"s\d+", t["shape"][0])}
    symbol = None
    if width > 1:
        # AOTAutograd can add a leading SymInt, save it for backward and return no gradient for it.
        if len(leading) != 1 or rows[0]["op"] != "placeholder" or rows[0]["value"] is not None:
            return None
        symbol = leading.pop()
        batch = {"node": rows[0]["name"]}
        rows = rows[1:]
    names = {r["name"]: i for i, r in enumerate(rows)}

    def encode(value):
        if isinstance(value, list):
            return [encode(x) for x in value]
        if isinstance(value, dict):
            if value.keys() == {"node"}:
                return {"node": names[value["node"]]}
            return {k: encode(v) for k, v in value.items()}
        return value

    signature = []
    for row in rows:
        op, args, value = row["op"], row["args"], row["value"]
        target = None if op == "placeholder" else row["target"]
        if symbol and target == "aten::view" and len(args) == 2 and isinstance(args[1], list):
            if args[1][:1] == [batch]:
                args = [args[0], [1, *args[1][1:]]]
        if symbol and op == "output" and len(args) == 1 and isinstance(args[0], list):
            outputs = args[0]
            if phase == "forward" and outputs.count(batch) == 1:
                args = [[v for v in outputs if v != batch]]
            elif phase == "backward" and outputs[:1] == [None]:
                args = [outputs[1:]]
        if symbol and isinstance(value, dict):
            shape = ["*".join(x for x in dim.split("*") if x != symbol) or "1" for dim in value["shape"]]
            value = dict(value, shape=shape)
        try:
            signature.append((op, target, encode(args), encode(row["kwargs"]), value, row.get("module")))
        except KeyError:
            # The removed scalar still feeds an operation or a non-shape argument.
            return None
    return digest(signature)


def _bind_compiler(rank, other, width):
    left, right = rank.get("compiler"), other.get("compiler")
    if left == right:
        return
    fields = ("compiler", "compiler_graphs", "singleton_fx")
    if left is None or right is None:
        # Native captures are mandatory. Only claim FX ownership if both widths recorded it.
        for field in fields:
            rank.pop(field, None)
        return
    error = "Different compiler implementations at the requested widths."
    if width != 1 or not left or not right or left.keys() != right.keys():
        raise ValueError(error)
    for scope, phases in left.items():
        if phases.keys() != right[scope].keys():
            raise ValueError(error)
        for phase, keys in phases.items():
            a, b = set(keys), set(right[scope][phase])
            old = [rank.get("singleton_fx", {}).get(k) for k in a - b]
            new = [other.get("singleton_fx", {}).get(k) for k in b - a]
            if None in old + new or sorted(old) != sorted(new):
                raise ValueError(error)
    # The requested width is strictly greater than one. Keep its dynamic FX origins intact.
    for field in fields:
        rank[field] = copy.deepcopy(other[field])


def _axis(a, b, n, m, target):
    if a == b:
        return a
    if isinstance(a, int) and isinstance(b, int) and a * m == b * n:
        return exact_div(a * target, n)
    if isinstance(a, list) and isinstance(b, list):
        # Shapes are stored as rational multiples of token_rows. Sequence length is rows / width.
        scale = Fraction(*a) * n
        if scale == Fraction(*b) * m:
            value = scale / target
            return [value.numerator, value.denominator]
    raise ValueError("A collective axis changes without a proven width or sequence rule.")


def _interfaces(left, right, n, m, width):
    a, b = left["interfaces"], right["interfaces"]
    if a.keys() != b.keys():
        raise ValueError("Native tensor sites differ between widths.")
    for key, value in a.items():
        other = b[key]
        if value == other:
            continue
        if value is None or other is None or value[0] != other[0]:
            raise ValueError("Module input dtype or optionality changed across widths.")
        dims = []
        for x, y in zip(value[1], other[1], strict=True):
            if x == y:
                dims.append(x)
            elif isinstance(x, list) and isinstance(y, list) and x[0] == y[0] == "rows":
                dims.append(["rows", *_axis(x[1:], y[1:], n, m, width)])
            elif isinstance(x, int) and isinstance(y, int):
                dims.append(_axis(x, y, n, m, width))
            else:
                raise ValueError("No symbolic rule for a module tensor across widths.")
        a[key] = [value[0], dims]


def _by_length(samples, width):
    result = defaultdict(list)
    for row in samples:
        lengths = {g[2] for g in row["geometry"]}
        if len(lengths) > 1 or any(g[1] != width or g[0] != width * g[2] for g in row["geometry"]):
            raise ValueError("Width interpolation requires aligned rectangular microbatches.")
        result[next(iter(lengths), 0), row["micro"]].append(row)
    return result


def _joint(rows, count, trials, pipeline):
    # Preserve nulls until the price panel checks the requested length and its endpoints.
    values = np.asarray([r["seconds"] for r in rows], dtype=object)
    if pipeline:
        observed = {row["step"]: j for j, row in enumerate(rows)}
        return values[[observed.get(i % trials, i % len(rows)) for i in range(count)]]
    return values[np.arange(count) % len(rows)]


def _wire_widths(left, right, width, trials):
    """Pair complete P2P observations at the same sequence shape and physical transaction."""
    if left.pipeline.links != right.pipeline.links:
        raise ValueError("Changing width changed the pipeline transport contract.")

    def align(program):
        result = defaultdict(dict)
        for item in program.data["pipeline"]["samples"]:
            identity = (
                *item["members"],
                item["forward"],
                item["backward"],
                *(t["shape"][0] if t else None for t in item["tensors"]),
            )
            result[identity][item["step"]] = item
        return result

    a, b = align(left), align(right)
    result = []
    for key in sorted(a.keys() & b.keys(), key=repr):
        for side, (source, program) in enumerate(((a, left), (b, right))):
            original = program.config["micro_batch_size"]
            rows = list(source[key].values())
            for i in range(trials):
                sample = copy.deepcopy(source[key].get(i % program.trials, rows[i % len(rows)]))
                for t in sample["tensors"]:
                    if t:
                        if t["shape"][1] != original:
                            raise ValueError("P2P sample has a different physical batch axis.")
                        t["shape"][1] = width
                        t["bytes"] = t["bytes"] // original * width
                sample.update(step=2 * i + side, source="width_interpolation")
                result.append(sample)
    return result


def interpolate_width(left, right, width: int):
    """Interpolate operator prices only when both native traces have the same launches and rank ownership."""
    a, b = left.config, right.config
    n, m = a["micro_batch_size"], b["micro_batch_size"]
    if (
        type(width) is not int
        or not n < width < m
        or a["packing"] != "bshd"
        or left.routing is not None
        or dict(a, micro_batch_size=m) != b
        or left.data.get("width_sources")
        or right.data.get("width_sources")
    ):
        raise ValueError("Two compatible measured widths must bracket the requested rectangular batch.")
    # Only width dependent fields are rebound. Native lines and FX records stay shared.
    data = dict(
        left.data,
        deployment=dict(a, micro_batch_size=width),
        ranks=[dict(rank) for rank in left.ranks],
        units={
            key: dict(spec, axes=dict(spec["axes"]), interfaces=dict(spec["interfaces"]))
            for key, spec in left.specs.items()
        },
        prices={key: dict(panel) for key, panel in left.data["prices"].items()},
    )
    data.pop("visits", None)  # First visits are specific to the physical launch shape.
    data["samples"] = sorted(left.samples | right.samples)
    data["width_sources"] = [dict(identity=p.identity, width=p.config["micro_batch_size"]) for p in (left, right)]
    # Alternating source rows are not a new simultaneous optimizer probe.
    if any("offload_probes" in p.data for p in (left, right)):
        data["width_offload_probes"] = [
            data.pop("offload_probes", None),
            copy.deepcopy(right.data.get("offload_probes")),
        ]
        for source, p in zip(data["width_sources"], (left, right), strict=True):
            source["trials"] = p.trials
    for rank, other in zip(data["ranks"], right.ranks, strict=True):
        for field in ("model", "rank", "mesh", "layers", "device", "placement", "torch_version", "cuda"):
            if rank[field] != other[field]:
                raise ValueError(f"Incompatible physical width inventory for {field}.")
        _bind_compiler(rank, other, n)
        rank["deployment"] = data["deployment"]
    alpha = (width - n) / (m - n)
    data["geometry"] = []
    data["pricing"] = "joint"
    trials = max(left.trials, right.trials)
    if left.pipeline:
        data["pipeline"] = dict(left.data["pipeline"], samples=_wire_widths(left, right, width, trials))
    data["trial_weights"] = [(1 - alpha) / trials, alpha / trials] * trials
    positions = defaultdict(set)
    for entry in schedule(a["num_microbatches"]):
        positions[entry.unit].add(entry.index)
    for key, spec in data["units"].items():
        upper = right.specs[key]
        rules = spec["axes"]
        if spec["lines"] != upper["lines"] or rules.keys() != upper["axes"].keys():
            raise ValueError(f"Changing microbatch width changed native launches in {key}.")
        _interfaces(spec, upper, n, m, width)
        for k, dims in rules.items():
            rules[k] = [_axis(u, v, n, m, width) for u, v in zip(dims, upper["axes"][k], strict=True)]
        dest = data["prices"][key]
        low = _by_length(dest["samples"], n)
        high = _by_length(right.data["prices"][key]["samples"], m)
        shared = low.keys() & high.keys()
        # Preserve gaps even when every length at a position was lost in the intersection.
        missing = positions[key] - {micro for _, micro in shared}
        if missing:
            dest["missing_positions"] = sorted(missing)
        dest["samples"] = []
        for point in sorted(shared):
            seq, micro = point
            # Alternate whole source trials so all units choose the same width before scheduling.
            a_prices = _joint(low[point], trials, left.trials, left.pipeline)
            b_prices = _joint(high[point], trials, right.trials, right.pipeline)
            prices = np.stack((a_prices, b_prices), axis=1).reshape(trials * 2, -1)
            geometry = [(width * seq, width, seq, width * seq * seq)] * len(left.ranks) if seq else []
            data["geometry"].extend(geometry)
            for index, row in enumerate(prices):
                dest["samples"].append(
                    dict(
                        step=index,
                        micro=micro,
                        geometry=geometry,
                        seconds=row.tolist(),
                        source="width_interpolation",
                    )
                )
    from .fit import calibration_identity

    data["identity"] = calibration_identity(data)
    # A singleton can have a distinct compiler graph. Only use a complete
    # pre-existing set of origins, including for native-only interpolation.
    compilers = [rank.get("compiler") for rank in data["ranks"]]
    for template in (left, right):
        if [rank.get("compiler") for rank in template.ranks] == compilers:
            return type(left)(data, template=template)
    raise ValueError("No measured width owns the required compiler origins on every rank.")
