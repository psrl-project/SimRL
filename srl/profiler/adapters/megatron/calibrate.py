"""Measure the kernel time a step spends outside every priced op family.

A step trace names what it actually executed. Anything that is not a GEMM, an attention
kernel, a collective, an optimizer, an elementwise op or one of the FLA gated-delta-net
kernels is *unnamed*: staging copies, fp32 gradient accumulations, concatenations, and fused
regions a compiled graph emits. Those are real per-token costs, and a kernel table cannot
price them because their population depends on how the framework stages its buffers.

This module turns one trace into a `FrameworkCalibration`: unnamed kernel seconds divided by
the tokens the traced step processed. That is a measurement, not a fit to end-to-end step
times, and it is per (model, framework build).

The FLA exclusion matters: the composition already charges the gated-delta-net core from
the `gdn_scan` table, so counting its kernels here would charge them twice.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ....cost.training.framework_calibration import FrameworkCalibration
from ..base.trace import categorize_kernel

# Kernels the gated-delta-net term already prices. FLA names its scan kernels per stage
# (`chunk_*`, `prepare_wy_repr_*`) and the convolution is part of the same layer.
_GDN_PATTERNS = (
    "chunk_gated_delta_rule",
    "chunk_bwd",
    "chunk_fwd",
    "prepare_wy_repr",
    "merge_16x16",
    "recompute_w_u",
    "causal_conv1d",
    "l2norm",
    "wy_fast",
    "solve_tril",
)


def is_unnamed_kernel(name: str) -> bool:
    """Return whether a kernel is outside every op family the composition prices."""
    if categorize_kernel(name) is not None:
        return False
    lowered = name.lower()
    return not any(pattern in lowered for pattern in _GDN_PATTERNS)


def unnamed_seconds(trace_path: str | Path) -> float:
    """Sum the device time of every unnamed kernel in one chrome trace."""
    trace = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    total = 0.0
    for event in trace.get("traceEvents", []):
        if event.get("ph") != "X" or event.get("cat") != "kernel":
            continue
        if is_unnamed_kernel(str(event.get("name", ""))):
            total += float(event.get("dur", 0.0)) / 1e6
    return total


def logits_factor_from_traces(
    first_stage_trace: str | Path,
    last_stage_trace: str | Path,
    *,
    table_logits_s: float,
) -> float:
    """Return the measured loss head's time over the time the `gemm` table prices.

    The two traces must be the same step on the first and last pipeline stages. The
    difference between their GEMM totals is the loss head's own GEMM work, because every
    other GEMM is identical on both stages.

    Args:
        first_stage_trace (str | Path): Trace of the same step on rank 0.
        last_stage_trace (str | Path): Trace of the same step on the last rank.
        table_logits_s (float): What the `gemm` table prices for the head's forward and
            wgrad shapes, over the step.

    Returns:
        float: The measured ratio; 1.0 when the table is right.

    Raises:
        ValueError: If `table_logits_s` is not positive.
    """
    if table_logits_s <= 0.0:
        raise ValueError(f"table_logits_s must be positive, got {table_logits_s!r}.")
    return (gemm_seconds(last_stage_trace) - gemm_seconds(first_stage_trace)) / table_logits_s


def gemm_seconds(trace_path: str | Path) -> float:
    """Sum the device time of `gemm`-categorized kernels in one chrome trace."""
    trace = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    total = 0.0
    for event in trace.get("traceEvents", []):
        if event.get("ph") != "X" or event.get("cat") != "kernel":
            continue
        if categorize_kernel(str(event.get("name", ""))) == "gemm":
            total += float(event.get("dur", 0.0)) / 1e6
    return total


def busy_union_seconds(trace_path: str | Path) -> float:
    """Return the wall time covered by at least one running kernel.

    Kernel timestamps are GPU-side and durations are not inflated by the profiler, so the
    union of their intervals is a trace-invariant measure of how long the device was busy.
    """
    trace = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    intervals: list[tuple[float, float]] = []
    for event in trace.get("traceEvents", []):
        if event.get("ph") != "X" or event.get("cat") != "kernel":
            continue
        start = float(event.get("ts", 0.0))
        duration = float(event.get("dur", 0.0))
        if duration > 0.0:
            intervals.append((start, start + duration))
    intervals.sort()
    covered = 0.0
    current: list[float] | None = None
    for start, end in intervals:
        if current is None:
            current = [start, end]
        elif start <= current[1]:
            current[1] = max(current[1], end)
        else:
            covered += current[1] - current[0]
            current = [start, end]
    if current is not None:
        covered += current[1] - current[0]
    return covered / 1e6


def build_calibration(
    first_stage_trace: str | Path,
    last_stage_trace: str | Path,
    *,
    tokens: int,
    layers: int,
    step_wall_s: float,
    model: str,
    logits_factor: float = 1.0,
    framework: str = "megatron_bridge",
    evidence: str = "",
    recompute: str = "",
    packing: str = "",
    tensor_parallel: int = 0,
    dtype: str = "",
) -> FrameworkCalibration:
    """Turn two traces of the same step into a calibration document.

    The first trace supplies the ordinary stage's unnamed population; the difference to the
    last stage is what the loss gather and its gradient scatter add there, and the caller
    supplies the logits factor measured from the two stages' GEMM totals.

    Args:
        first_stage_trace (str | Path): Trace of the step on rank 0.
        last_stage_trace (str | Path): Trace of the same step on the last rank.
        tokens (int): Tokens the step processed on each rank.
        layers (int): Transformer layers one rank holds, `num_layers / pp`.
        step_wall_s (float): The traced step's wall-clock seconds from the same run. The
            trace's own span is not used because the profiler perturbs host timing.
        model (str): Checkpoint or family name, recorded so the file cannot migrate silently.
        logits_factor (float): Measured loss head over its table time; see
            `logits_factor_from_traces`.
        framework (str): Framework build the traces describe.
        evidence (str): Human-readable provenance.
        recompute (str): Recompute mode the traced step ran.
        packing (str): ``"thd"`` or ``"bshd"``.
        tensor_parallel (int): TP degree the traced ranks ran.
        dtype (str): Canonical activation dtype.

    The traced shape and switches are stored in the document. The coefficient's value is
    only meaningful for a schedule whose unnamed population has the same shape, and the
    consumer refuses a mismatch rather than discovering it as a few percent of error.

    Returns:
        FrameworkCalibration: The measured coefficients.

    Raises:
        ValueError: If `tokens` or `layers` is not positive, or the last stage carries less
            unnamed time than the first, which would mean the two traces are not one step.
    """
    if tokens <= 0 or layers <= 0:
        raise ValueError(f"tokens and layers must be positive, got {tokens!r}, {layers!r}.")
    first = unnamed_seconds(first_stage_trace)
    last = unnamed_seconds(last_stage_trace)
    extra = last - first
    if extra < 0.0:
        raise ValueError(
            f"The last stage carries {last:.4f}s of unnamed kernels against the first "
            f"stage's {first:.4f}s; these traces are not the same step."
        )
    denominator = layers * tokens / 1e6
    dispatch = step_wall_s - busy_union_seconds(first_stage_trace)
    if dispatch < 0.0:
        raise ValueError(
            f"The traced step's wall ({step_wall_s:.4f}s) is shorter than the time its kernels "
            f"covered ({busy_union_seconds(first_stage_trace):.4f}s); check that --step-wall-s "
            "is the same run's traced step."
        )
    return FrameworkCalibration(
        framework=framework,
        model=model,
        unmatched_s_per_layer_mtoken=first / denominator,
        logits_factor=logits_factor,
        last_stage_unmatched_s_per_layer_mtoken=extra / denominator,
        dispatch_s_per_mtoken=dispatch / (tokens / 1e6),
        evidence=evidence,
        trace_tokens=tokens,
        trace_layers=float(layers),
        trace_recompute=recompute,
        trace_packing=packing,
        trace_tensor_parallel=tensor_parallel,
        trace_dtype=dtype,
        trace_step_wall_s=step_wall_s,
    )


def main() -> None:
    """Write one calibration document from one trace."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-trace", required=True, help="Rank 0's trace_step*.json.")
    parser.add_argument("--last-trace", required=True, help="Last rank's trace_step*.json.")
    parser.add_argument("--tokens", required=True, type=int, help="Tokens in the traced step.")
    parser.add_argument(
        "--layers", required=True, type=int, help="Transformer layers on the traced rank."
    )
    parser.add_argument(
        "--step-wall-s",
        required=True,
        type=float,
        help="The traced step's wall seconds from the same run.",
    )
    parser.add_argument("--model", required=True, help="Checkpoint or model family name.")
    parser.add_argument(
        "--logits-factor",
        type=float,
        default=1.0,
        help="Measured loss head over its table time; see logits_factor_from_traces.",
    )
    parser.add_argument("--framework", default="megatron_bridge")
    parser.add_argument("--evidence", default="")
    parser.add_argument("--recompute", default="", help="Recompute mode the traced step ran.")
    parser.add_argument("--packing", default="", help="thd or bshd.")
    parser.add_argument("--tensor-parallel", type=int, default=0)
    parser.add_argument("--dtype", default="", help="Canonical activation dtype.")
    parser.add_argument("--out", required=True, help="Destination JSON path.")
    args = parser.parse_args()
    calibration = build_calibration(
        args.first_trace,
        args.last_trace,
        tokens=args.tokens,
        layers=args.layers,
        step_wall_s=args.step_wall_s,
        model=args.model,
        framework=args.framework,
        logits_factor=args.logits_factor,
        evidence=args.evidence,
        recompute=args.recompute,
        packing=args.packing,
        tensor_parallel=args.tensor_parallel,
        dtype=args.dtype,
    )
    Path(args.out).write_text(
        json.dumps(calibration.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{calibration.unmatched_s_per_layer_mtoken:.4f} s/Mtoken/layer, last-stage extra "
        f"{calibration.last_stage_unmatched_s_per_layer_mtoken:.4f}, dispatch "
        f"{calibration.dispatch_s_per_mtoken:.4f}, logits "
        f"x{calibration.logits_factor:.3f} ({unnamed_seconds(args.first_trace):.4f}s / "
        f"{unnamed_seconds(args.last_trace):.4f}s over {args.tokens} tokens)"
    )


if __name__ == "__main__":
    main()
