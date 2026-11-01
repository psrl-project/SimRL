"""Reduce a staleness sweep tree to the target lengths of consumed and dropped trajectories.

Never re-simulates. Walks `<root>/<preset>/<point>/`, reduces every run that
has a `request` stream, and writes one JSON keyed `<preset>/<point>`. A run that
consumed nothing has no length comparison to make, so it is named and left out.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from srl._logging import setup_logging, srl_logger
from srl.diagnosis.staleness import LengthBias, length_bias
from srl.telemetry.store import JsonlStore

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = REPO_ROOT / "outputs" / "simulate" / "staleness_throughput"
DEFAULT_OUT = DEFAULT_ROOT / "length_bias.json"


def _finite(value: float) -> float | None:
    """Map NaN to None so the file stays strict JSON."""
    return None if math.isnan(value) else value


def to_record(bias: LengthBias) -> dict:
    """
    Flatten one run's `LengthBias` into the JSON record the figure reads.

    Args:
        bias (LengthBias): One run's reduced lengths.

    Returns:
        dict: Both length arrays and every summary the reducer defines.
    """
    return {
        "consumed_target_len": list(bias.consumed_target_len),
        "dropped_target_len": list(bias.dropped_target_len),
        "mean_consumed": bias.mean_consumed,
        "mean_dropped": _finite(bias.mean_dropped),
        "ratio": _finite(bias.ratio),
        "top_decile_cut": bias.top_decile_cut,
        "top_decile_dropped_pct": bias.top_decile_dropped_pct,
        "overall_dropped_pct": bias.overall_dropped_pct,
        "enrichment": _finite(bias.enrichment),
    }


def reduce_tree(root: Path, logs_subdir: str = "logs") -> dict[str, dict]:
    """
    Reduce every run under `root` that has a `request` stream.

    Args:
        root (Path): Sweep root holding `<preset>/<point>/` run directories.
        logs_subdir (str): Name of the telemetry directory under each run.

    Returns:
        dict[str, dict]: `<preset>/<point>` to that run's record, in path order.

    Raises:
        SystemExit: If no run could be reduced.
    """
    records: dict[str, dict] = {}
    for request in sorted(root.glob(f"*/*/{logs_subdir}/request.jsonl")):
        run_dir = request.parent.parent
        key = f"{run_dir.parent.name}/{run_dir.name}"
        try:
            records[key] = to_record(length_bias(JsonlStore(run_dir / logs_subdir)))
        except ValueError as exc:
            srl_logger.warning(f"Skipping {key}: {exc}")
    if not records:
        raise SystemExit(f"No reducible run with a request stream under {root!s}.")
    return records


def main(argv: list[str] | None = None) -> None:
    setup_logging()

    parser = argparse.ArgumentParser(
        description="Write the consumed and dropped target lengths of every run in a staleness sweep tree."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Sweep root of <preset>/<point> runs.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Destination JSON.")
    parser.add_argument(
        "--logs-subdir", default="logs", help="Name of the logs subdirectory under each run directory."
    )
    args = parser.parse_args(argv)

    records = reduce_tree(args.root, logs_subdir=args.logs_subdir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, allow_nan=False), encoding="utf-8")
    srl_logger.info(f"Wrote {len(records)} points to {args.out}.")


if __name__ == "__main__":
    main()
