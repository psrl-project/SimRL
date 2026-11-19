"""Diagnose one validate row with the readers and probes you name, and report where the hypothesis tree stands.

This is the loop the analysis agent runs, written out as a script. It replays the row with full
telemetry, refuses to continue unless the replay reproduces the row, runs the readers, and prints
what `hypotheses.py` says about the tree in `<out>/hypotheses.json`. Add questions and hypotheses, and conclude
them, with that script.

Usage, where `<commit>` is the commit the row recorded under `code`:
    python workflow/_shared/scripts/workspace.py run --commit <commit> -- python examples/diagnosis/run_example.py \\
        --summary outputs/simulate/validate_smoke/summary.json \\
        --out /tmp/diagnosis_example \\
        --readers train_wait solo_finish --probes ready_backlog

The reader and probe files must already be in `workflow/analysis/experiments/readers/` and `.../probes/`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from srl.diagnosis.readers import DEFAULT_READERS

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    """Load a script by path. The workflow scripts are not a package."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--row-id", help="Row to diagnose. Default: the first row pick_rows.pick chooses.")
    parser.add_argument("--control-arm", default="control")
    parser.add_argument("--readers", nargs="*", default=[])
    parser.add_argument("--probes", nargs="*", default=[])
    args = parser.parse_args()

    scripts = ROOT / "workflow"
    replay = _load("ex_replay", scripts / "analysis" / "scripts" / "replay.py")
    pick_rows = _load("ex_pick_rows", scripts / "analysis" / "scripts" / "pick_rows.py")
    diagnose = _load("ex_diagnose", scripts / "analysis" / "scripts" / "diagnose.py")
    hypotheses = _load("ex_hypotheses", scripts / "analysis" / "scripts" / "hypotheses.py")
    collect = _load("ex_collect", scripts / "validate" / "scripts" / "collect.py")

    summary = json.loads(args.summary.read_text())
    chosen = pick_rows.pick(summary, args.control_arm)
    pick = next((c for c in chosen if c["row_id"] == args.row_id), None) if args.row_id else chosen[0]
    if pick is None:
        print(f"Row {args.row_id!r} is not among the gated rows: {[c['row_id'] for c in chosen]}")
        return 2
    row = next(r for r in summary["rows"] if r["row_id"] == pick["row_id"])
    print(f"row {row['row_id']}: {pick['reason']}")

    trace_dir = args.out / "trace"
    sim, result, n_instances = replay.run(row, ROOT, trace_dir, probes=args.probes)
    fidelity = replay.fidelity(row, collect.measure(sim, result, n_instances))
    failed = [(key, detail) for key, ok, detail in fidelity if not ok]
    print("fidelity:", "all gated fields match the row" if not failed else f"MISMATCH {failed}")
    if failed:
        return 1

    diagnosis = diagnose.write(
        sim, trace_dir, args.out, row, pick["reason"], readers=[*DEFAULT_READERS, *args.readers]
    )
    print("readers ran:", diagnosis["readers"]["ran"])
    for name, reason in diagnosis["readers"]["skipped"].items():
        print(f"readers skipped: {name}: {reason}")

    decision = hypotheses.decide(hypotheses.load(args.out / "hypotheses.json"))
    print(f"hypothesis tree: {decision.reason} ({decision.kind})")
    print("diagnosis:", args.out / "diagnosis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
