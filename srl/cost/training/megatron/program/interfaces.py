"""Bind actual module tensor interfaces to token rows or expert load, independently of duration."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction


def observations(batch, ordinal, block):
    """Read input, output and gradient geometry without inspecting the corresponding durations."""
    result = {}
    prefix = f"{ordinal}/"
    for r, row in enumerate(batch):
        if "interfaces" not in row:
            raise ValueError("This capture lacks module tensor evidence.")
        line = row["windows"][ordinal]["chunks"]
        declared = set()
        seen = Counter()
        for item in line:
            name = item["op"]
            if name.endswith("_grad"):
                declared.add((item["layer"], name, "gradient"))
            elif name in ("embedding", "final_norm", "projection") or item["layer"] >= 0:
                declared.update((item["layer"], name, d) for d in ("input", "output"))
        for key, value in row["interfaces"].items():
            if not key.startswith(prefix):
                continue
            _, index, direction = key.split("/")
            i = int(index)
            if i not in range(len(line)) or direction not in ("input", "output", "gradient"):
                raise ValueError("Tensor metadata has an invalid native owner.")
            if value is not None and any(type(x) is not int or x < 0 for x in value[1]):
                raise ValueError("An observed tensor extent is invalid.")
            mark = line[i]
            if "collective" in mark or "wait" in mark:
                raise ValueError("A communication event cannot own a module tensor.")
            seen[mark["layer"], mark["op"], direction] += 1
            result[f"{r}/{i}/{direction}"] = value
        if seen != Counter(declared):
            raise ValueError(f"Missing or duplicated module tensor ownership in {block.key} on rank {r}.")
    return result


def _loads(lines):
    counts = {}
    for r, line in enumerate(lines):
        for tag in line:
            call = tag.get("collective", {})
            if call.get("flow") == "dispatch":
                key = r, call["layer"]
                payload = sum(call["recv"])
                if counts.setdefault(key, payload) != payload:
                    raise ValueError("Expert inputs and router weights have inconsistent payloads.")
    return counts


def sample(batch, j, block, lines, geometry):
    """Group tensor records and concrete dispatch sizes from the same native microbatch."""
    return observations(batch, j, block), geometry, _loads(lines)


def derive(samples, lines):
    """Use a symbolic extent only if it reproduces every independent calibration observation."""
    fields = samples[0][0]
    if any(row.keys() != fields.keys() for row, _, _ in samples):
        raise ValueError("The model changed module input/output ownership across shapes.")
    result = {}
    for key, value in fields.items():
        rank, pos, _ = key.split("/")
        r = int(rank)
        tag = lines[r][int(pos)]
        if value is None:
            if any(row[key] is not None for row, _, _ in samples):
                raise ValueError("An optional input changed during calibration.")
            result[key] = None
            continue
        dtype, shape = value
        if any(row[key] is None or row[key][0] != dtype or len(row[key][1]) != len(shape) for row, _, _ in samples):
            raise ValueError("A native module tensor changed its dtype or number of axes.")
        dims = []
        for axis, size in enumerate(shape):
            values = [row[key][1][axis] for row, _, _ in samples]
            if all(v == size for v in values):
                dims.append(size)
                continue
            choices = {"rows": [geom[r][0] for _, geom, _ in samples]}
            owner = r, tag["layer"]
            if tag["op"].startswith("experts") and all(owner in loads for _, _, loads in samples):
                choices["expert_rows"] = [loads[owner] for _, _, loads in samples]
            for source, bases in choices.items():
                ratios = {Fraction(v, base) for v, base in zip(values, bases, strict=True) if base}
                if len(ratios) != 1:
                    continue
                factor = ratios.pop()
                if all(v == factor * base for v, base in zip(values, bases, strict=True)):
                    dims.append([source, factor.numerator, factor.denominator])
                    break
            else:
                raise ValueError(f"No tensor shape rule covers native interface {key} axis {axis}.")
        result[key] = [dtype, dims]
    return result


def materialize(spec, geometry, loads=None):
    """Return actual tensor shapes, leaving a routed dimension symbolic when only the prior is known."""
    bound = {}
    for key, value in spec["interfaces"].items():
        if value is None:
            bound[key] = None
            continue
        rank, pos, _ = key.split("/")
        r = int(rank)
        dtype, shape = value
        dims = []
        for axis in shape:
            if isinstance(axis, int):
                dims.append(axis)
                continue
            source, num, den = axis
            if source == "expert_rows":
                if loads is None:
                    dims.append("expert_rows")
                    continue
                size = loads[r, spec["lines"][r][int(pos)]["layer"]]
            elif source == "rows":
                size = geometry[r][0]
            else:
                raise ValueError("Unknown physical tensor axis.")
            n, rem = divmod(size * num, den)
            if rem:
                raise ValueError("A predicted module tensor has a fractional extent.")
            dims.append(n)
        bound[key] = [dtype, dims]
    return bound


def verify(spec, batch, j, block, lines, geometry):
    native, _, loads = sample(batch, j, block, lines, geometry)
    predicted = materialize(spec, geometry, loads)
    if native != predicted:
        raise ValueError(f"The predicted {block.key} tensor interfaces differ from the independent witness.")
    return predicted
