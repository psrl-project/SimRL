"""Validate native 1F1B traffic before mapping physical intervals to logical microbatch columns."""

from __future__ import annotations

import math

from srl.cost.graph.semantic.bind import Binding

from ..blocks import ScheduleEntry
from .plan import Exchange, Pipeline


def _duration(window: dict, expected: str) -> float:
    if window["phase"] != expected or window["micro"] != -1 or window.get("pieces"):
        raise ValueError(f"Unexpected activity at a {expected} boundary.")
    if "chunks" in window:
        chunks = window["chunks"]
        if len(chunks) != 1 or chunks[0]["op"] != f"{expected}_envelope" or "collective" in chunks[0]:
            raise ValueError("A pipeline boundary contains unassigned work.")
        seconds = chunks[0]["us"] * 1e-6
    else:
        seconds = window["local_ms"] * 1e-3
    if not math.isfinite(seconds) or seconds < 0 or (expected == "pipeline" and not seconds):
        raise ValueError("Invalid pipeline interval duration.")
    return seconds


def _align_rank(rank: int, row: dict, plan: Pipeline) -> None:
    """Account for every sync span before, between and after point-to-point operations."""
    actions = plan.orders[rank]
    windows = row["windows"]
    records = row.get("pipeline", ())
    if len(windows) != 2 * len(actions) + 3 or len(records) != sum(isinstance(a, Exchange) for a in actions):
        raise ValueError(f"Incomplete pipeline windows on rank {rank}.")
    mapping = {0: 0}
    previous = None
    calls = {}
    for i, op in enumerate(actions):
        pos = 2 * i + 1
        if isinstance(op, ScheduleEntry):
            if previous:
                mapping[pos - 1] = plan.positions[plan.after[previous]]
            previous = op
            mapping[pos] = plan.positions[op]
            continue
        raw = records[len(calls)]
        downstream = rank == op.left
        if (
            raw["peer"] != (op.right if downstream else op.left)
            or raw["downstream"] != downstream
            or (raw["forward"] is None) != (op.forward is None)
            or (raw["backward"] is None) != (op.backward is None)
        ):
            raise ValueError(f"Unexpected pipeline peer or direction at {op.name}.")
        # The first receive follows zeroing. Its extra sync span is on the receive side of the transfer.
        local = _duration(windows[pos - 1 if previous else pos + 1], "sync")
        calls[op.name] = dict(raw, seconds=_duration(windows[pos], "pipeline"), local_s=local, after=not previous)
    mapping[len(windows) - 3] = plan.positions[plan.after[previous]]
    mapping[len(windows) - 2] = len(plan.entries) - 2
    mapping[len(windows) - 1] = len(plan.entries) - 1
    if set(mapping.values()) != set(range(len(plan.entries))):
        raise ValueError("Pipeline activity did not cover every schedule entry.")
    row["windows"] = [windows[j] for j in sorted(mapping, key=mapping.get)]
    row["links"] = calls
    if "interfaces" in row:
        fields = {}
        for key, value in row["interfaces"].items():
            j, slot = key.split("/", 1)
            if int(j) not in mapping:
                raise ValueError("A module interface is inside a pipeline transfer.")
            fields[f"{mapping[int(j)]}/{slot}"] = value
        row["interfaces"] = fields


def tensor(rows: dict, rank: dict, dtype: str) -> dict:
    """Resolve the real wire shape after packing, rectangular padding and sequence parallelism."""
    mesh = rank["mesh"]
    width = 1 if rank["deployment"]["packing"] == "thd" else len(rows["lengths"])
    partitions = len(mesh["tp"]) if mesh["sequence_parallel"] else 1
    dims = Binding(dict(rows=rows["token_rows"], width=width, parts=partitions, hidden=rank["model"]["hidden_size"]))
    shape = list(dims.resolve(("shard(exact_div(rows, width), parts)", "width", "hidden")))
    byte_width = {"torch.float16": 2, "torch.bfloat16": 2, "torch.float32": 4}.get(dtype)
    if min(shape) < 1 or byte_width is None:
        raise ValueError("Invalid pipeline sequence shard or activation dtype.")
    return dict(shape=shape, dtype=dtype, bytes=math.prod(shape) * byte_width)


def validate_payload(payload, rank, dtype):
    """Verify the wire tensor before treating its length as a price coordinate."""
    length, width, hidden = payload["shape"]
    if not all(type(v) is int and v > 0 for v in (length, width, hidden)):
        raise ValueError("Invalid pipeline tensor extent.")
    mesh, config = rank["mesh"], rank["deployment"]
    if config["packing"] == "thd" and width != 1:
        raise ValueError("A packed transmission has a single physical batch row.")
    rows = length * width * (len(mesh["tp"]) if mesh["sequence_parallel"] else 1)
    if payload != tensor({"token_rows": rows, "lengths": range(width)}, rank, dtype):
        raise ValueError("The P2P price does not match the declared hidden size, dtype or wire bytes.")


def align_pipeline(batch, ranks, layout):
    """Check both endpoints independently of prices, then retain the observation on its own rank."""
    if ranks[0]["deployment"].get("pp", 1) == 1:
        if any(row.get("pipeline") for row in batch):
            raise ValueError("Unexpected pipeline traffic for a single stage.")
        return
    plan = Pipeline(ranks, layout.count)
    for r, row in enumerate(batch):
        _align_rank(r, row, plan)
    for op in plan.exchanges:
        left, right = [batch[r]["links"][op.name] for r in op.members]
        if any(left[k] != right[k] for k in ("forward", "backward", "implementation")):
            raise ValueError(f"Pipeline endpoints disagree at {op.name}.")
        for side, micro in (("forward", op.forward), ("backward", op.backward)):
            if micro is None:
                continue
            actual = left[side]
            for r in op.members:
                expected = tensor(layout.column(micro)[r], ranks[r], actual["dtype"])
                if actual != expected:
                    raise ValueError(f"Incorrect {side} payload at {op.name}: {actual!r} expected {expected!r}.")
