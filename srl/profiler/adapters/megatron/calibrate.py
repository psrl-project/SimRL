"""Measure the kernel time a step spends outside every priced op family.

A step trace names what it actually executed. Anything that is not a GEMM, an attention
kernel, a collective, an optimizer, an elementwise op or one of the FLA gated-delta-net
kernels is *unnamed*: staging copies, fp32 gradient accumulations, concatenations, and fused
regions a compiled graph emits. Those are real per-token costs, and a kernel table cannot
price them because their population depends on how the framework stages its buffers.

This module turns one trace into a `FrameworkCalibration`: unnamed kernel seconds divided by
the tokens the traced step processed. That is a measurement, not a fit to end-to-end step
times, and it is per (model, framework build).

The FLA exclusion matters: the composition already charges the gated-delta-net term from a
`gdn` table, so counting its kernels here would charge them twice.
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


def build_calibration(
    trace_path: str | Path,
    *,
    tokens: int,
    model: str,
    framework: str = "megatron_bridge",
    evidence: str = "",
) -> FrameworkCalibration:
    """Turn one trace into a calibration document.

    Args:
        trace_path (str | Path): A `trace_step*.json` exported by the profiler.
        tokens (int): Tokens the traced step processed on the traced rank, which is the
            denominator the per-million-token rate is taken over.
        model (str): Checkpoint or family name, recorded so the file cannot migrate silently.
        framework (str): Framework build the trace describes.
        evidence (str): Human-readable provenance.

    Returns:
        FrameworkCalibration: The measured rate.

    Raises:
        ValueError: If `tokens` is not positive.
    """
    if tokens <= 0:
        raise ValueError(f"tokens must be positive, got {tokens!r}.")
    seconds = unnamed_seconds(trace_path)
    return FrameworkCalibration(
        framework=framework,
        model=model,
        unmatched_s_per_mtoken=seconds / (tokens / 1e6),
        evidence=evidence,
    )


def main() -> None:
    """Write one calibration document from one trace."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, help="Path to a trace_step*.json.")
    parser.add_argument("--tokens", required=True, type=int, help="Tokens in the traced step.")
    parser.add_argument("--model", required=True, help="Checkpoint or model family name.")
    parser.add_argument("--framework", default="megatron_bridge")
    parser.add_argument("--evidence", default="")
    parser.add_argument("--out", required=True, help="Destination JSON path.")
    args = parser.parse_args()
    calibration = build_calibration(
        args.trace,
        tokens=args.tokens,
        model=args.model,
        framework=args.framework,
        evidence=args.evidence,
    )
    Path(args.out).write_text(
        json.dumps(calibration.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{calibration.unmatched_s_per_mtoken:.4f} s/Mtoken from {args.trace} "
        f"({unnamed_seconds(args.trace):.4f} s over {args.tokens} tokens)"
    )


if __name__ == "__main__":
    main()
