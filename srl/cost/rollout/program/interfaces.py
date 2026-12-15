"""Retain rank-local FX tensor expressions and operator interfaces for future scheduler steps."""

from __future__ import annotations

import math
from dataclasses import dataclass

from srl.cost.graph.semantic.bind import Binding

_ITEM_BYTES = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "int16": 2,
    "float16": 2,
    "bfloat16": 2,
    "int32": 4,
    "float32": 4,
    "int64": 8,
    "float64": 8,
}


def program_identity(programs):
    """Describe the same FX owners across processes, independent of symbolic variable spelling."""
    graphs = [
        [(n["op"], n["target"], n["inputs"], n["writes"], n["module"]) for n in g["nodes"]]
        for g in programs
    ]
    partitions = [
        [(name, [(n["op"], n["target"], n["inputs"]) for n in rows]) for name, rows in g["pieces"].items()]
        for g in programs
    ]
    return [graphs, partitions]


def token_dimension(rows):
    """Only use tensor axes whose meaning follows from the runner input interface."""
    axes = {"input_ids": -1, "inputs_embeds": -2, "positions": -1}
    candidates = set()
    for row in rows:
        if row["op"] != "placeholder" or not isinstance(row["value"], dict):
            continue
        name = row["target"].casefold().strip("_").removeprefix("l_")
        if name in axes:
            shape = row["value"]["shape"]
            if len(shape) < abs(axes[name]):
                raise ValueError(f"Invalid shape for compiler input {name!r}.")
            candidates.add(shape[axes[name]])
    if len(candidates) != 1:
        raise ValueError(f"Unresolved or conflicting FX token dimensions {sorted(candidates)}.")
    symbol = candidates.pop()
    if not (symbol.isidentifier() or symbol.isdecimal()):
        raise ValueError(f"Cannot invert FX input extent {symbol!r}.")
    return symbol


def _tensor_values(value):
    if isinstance(value, list):
        for child in value:
            yield from _tensor_values(child)
    elif isinstance(value, dict):
        yield [value["dtype"], value["shape"]]


def region_interface(rows, token_axis):
    """Save local shapes as compiled. Tensor parallel sharding has already taken place."""
    tensors = {}
    linears = []
    collectives = []
    inputs = []
    for row in rows:
        name = row["name"]
        outputs = list(_tensor_values(row["value"]))
        if outputs:
            tensors[name] = outputs
        if row["op"] == "placeholder":
            inputs.append(name)
            continue
        op = row["target"].rsplit("::", 1)[-1].rsplit(".", 1)[-1]
        if op in ("linear", "mm") and len(row["inputs"]) >= 2:
            linears.append([op, name, *row["inputs"][:2]])
        if op in ("all_reduce", "all_gather", "reduce_scatter") and row["inputs"]:
            collectives.append([name, op.replace("_", ""), row["inputs"][0], row["kwargs"].get("group_name")])
    return dict(
        axis=token_axis,
        tensors=tensors,
        inputs=inputs,
        outputs=rows[-1]["inputs"],
        linears=linears,
        collectives=collectives,
    )


@dataclass(frozen=True)
class BoundRegion:
    """Compiler shapes and communication payloads before assigning device time."""

    tensors: dict
    gemms: dict
    collectives: tuple


def bind_interface(interface, padded):
    axis = interface["axis"]
    if axis.isdecimal() and int(axis) != padded:
        raise ValueError(f"Static FX branch requires {axis} tokens, got {padded}.")
    binding = Binding({axis: padded})
    tensors = {
        name: tuple((dtype, binding.resolve(shape)) for dtype, shape in outputs)
        for name, outputs in interface["tensors"].items()
    }

    def tensor(name):
        values = tensors.get(name, ())
        if len(values) != 1:
            raise ValueError(f"Missing unique FX tensor for {name!r}.")
        return values[0]

    gemms = {}
    for op, name, x, w in interface["linears"]:
        _, lhs = tensor(x)
        _, weight = tensor(w)
        _, result = tensor(name)
        if not lhs or len(weight) != 2:
            raise ValueError(f"Invalid local matrix operands at {name!r}.")
        n, k = weight if op == "linear" else weight[::-1]
        if lhs[-1] != k or result != (*lhs[:-1], n):
            raise ValueError(f"Local FX projection disagrees with its output at {name!r}.")
        gemms[name] = (math.prod(lhs[:-1]), n, k)
    payloads = []
    for name, op, value, group in interface["collectives"]:
        dtype, shape = tensor(value)
        if dtype not in _ITEM_BYTES:
            raise ValueError(f"Unpriced collective dtype {dtype!r}.")
        payloads.append((name, op, group, math.prod(shape) * _ITEM_BYTES[dtype]))
    return BoundRegion(tensors, gemms, tuple(payloads))
