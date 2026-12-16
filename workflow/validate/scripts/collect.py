"""Turn raw simulator results into the per-arm record the gates expect.

The in-process harness returns a `SimResult`. This module measures it the same way the existing
sweeps do, so a point run here is comparable with one run through `headroom_probe`.
"""

from __future__ import annotations

from typing import Any, Sequence

from srl.simulator.measure import gated_values


def logging_state(sim) -> dict[str, bool | str]:
    """
    Return how a finished run logged, in the terms that decide which engine path it took.

    Args:
        sim: A finished `Simulator`.

    Returns:
        dict[str, bool | str]: Whether telemetry was on, whether per-resident detail was written, whether the
            rollout engine batched iterations because no per-event stream was written, and which rollout
            engine actually ran, since `auto` falls back to the native one without saying so.
    """
    telemetry = sim.telemetry
    return {
        "enabled": telemetry.enabled,
        "instance_detail": telemetry.instance_detail,
        "suppressed": any(telemetry.instance_stream_suppressed(inst.instance_id) for inst in sim.instances),
        "engine": sim._backend,
    }


def measure(sim, result, n_instances: int) -> dict[str, Any]:
    """
    Measure one finished run into a gate-ready record.

    Args:
        sim: A finished `Simulator`.
        result (SimResult): The result `sim.run()` returned.
        n_instances (int): Instances the run used.

    Returns:
        dict: Span, consumed counts, tokens per group, concurrency, preemptions, and outcome flags.
    """
    return {
        **gated_values(sim, result, n_instances),
        "livelocked": result.livelocked,
        "logging": logging_state(sim),
    }


def compare_rows(rows: Sequence[dict[str, Any]], control: str) -> list[dict[str, Any]]:
    """Attach each row's speedup against `control` at the same point."""
    by_point: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["arm"] == control:
            by_point[row["point"]] = row
    out = []
    for row in rows:
        base = by_point.get(row["point"])
        out.append({**row, "speedup": base["span"] / row["span"] if base else float("nan")})
    return out
