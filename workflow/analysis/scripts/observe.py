"""Replay one validate row with probes attached, gate it, and run the readers you name on its trace.

Two modes. `run` replays the row, so the fidelity gate decides whether the trace describes the row. `read` runs
more readers on the trace of a replay that already passed, without replaying again. A reader that needs the
cost model or the phase reconstruction needs `run`. A reader that reads only streams works in either.

Every run records the row's `rerun.spec` in `fidelity_<tag>.json`, so each re-run can be shown to use the same
spec. Evidence for a hypothesis should be cited from `outputs/analysis/`, which these write, not from the
`/tmp` trace, which the next re-run of the same row from the same workspace overwrites.

Usage, where `<workspace>` is the dev workspace (or `root`) holding the code the row was recorded on. `read` must
run in the same workspace as the `run` that wrote the trace, since each workspace has its own scratch directory:
    python workflow/_shared/scripts/workspace run <workspace> -- \\
        python workflow/analysis/scripts/observe.py run --summary <summary.json> --row-id kv0.60/thunder_5s \\
        --probes session_hung,session_capacity --readers resume_cache,session_tick --tag base
    python workflow/_shared/scripts/workspace run <workspace> -- \\
        python workflow/analysis/scripts/observe.py read --summary <summary.json> --row-id kv0.60/thunder_5s \\
        --gate-tag base --readers kv_pool --tag base
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "workflow" / "analysis" / "scripts"
_SHARED = str(ROOT / "workflow" / "_shared" / "scripts")
if _SHARED not in sys.path:
    sys.path.insert(0, _SHARED)

from workspace import identity  # noqa: E402


def _load(name: str, path: Path):
    """Load a script by path. The workflow scripts are not a package."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _names(text: str) -> list[str]:
    return [item for item in text.split(",") if item]


def _paths(summary: Path, row_id: str) -> tuple[Path, Path]:
    """Return the trace directory and the output directory of a row."""
    experiment, key = summary.parent.name, row_id.replace("/", "_")
    return identity.scratch_root() / experiment / key, ROOT / "outputs" / "analysis" / experiment / key


def _merge(path: Path, diagnosis: dict) -> None:
    """Merge a diagnosis into the file of the same tag, so readers can be run in several calls."""
    existing = json.loads(path.read_text()) if path.is_file() else {}
    names = {check["name"] for check in diagnosis["checks"]}
    existing["checks"] = [c for c in existing.get("checks", []) if c["name"] not in names] + diagnosis["checks"]
    old = existing.get("readers", {})
    existing["readers"] = {
        "ran": sorted(set(old.get("ran", [])) | set(diagnosis["readers"]["ran"])),
        "skipped": diagnosis["readers"]["skipped"],
    }
    existing.update({k: v for k, v in diagnosis.items() if k not in ("checks", "readers")})
    path.write_text(json.dumps(existing, indent=1, default=str))


def run(args: argparse.Namespace) -> int:
    """Re-run, gate, record, and run the named readers. Returns 2 when the fidelity gate fails."""
    rerun = _load("observe_rerun", SCRIPTS / "rerun.py")
    diagnose = _load("observe_diagnose", SCRIPTS / "diagnose.py")
    collect = _load("observe_collect", ROOT / "workflow" / "validate" / "scripts" / "collect.py")

    row = next(r for r in json.loads(args.summary.read_text())["rows"] if r["row_id"] == args.row_id)
    trace_dir, out_dir = _paths(args.summary, args.row_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    probes, readers = _names(args.probes), _names(args.readers)

    started = time.perf_counter()
    sim, result, n_instances = rerun.run(row, ROOT, trace_dir, probes=probes, allow_silent_probes=args.allow_silent)
    wall = time.perf_counter() - started
    print(f"[{args.row_id}] trace written to {trace_dir}", flush=True)
    checks = rerun.fidelity(row, collect.measure(sim, result, n_instances))
    ok = all(check[1] for check in checks)
    print(f"[{args.row_id}] rerun {wall:.1f}s fidelity_ok={ok}", flush=True)
    record = {
        "ok": ok,
        "replay_wall_s": wall,
        "probes": probes,
        "spec": row["rerun"]["spec"],
        "kv_blocks": sim.cfg.kv_blocks,
        "block_size": sim.cfg.block_size,
        "checks": checks,
    }
    (out_dir / f"fidelity_{args.tag}.json").write_text(json.dumps(record, indent=1))
    if not ok:
        for check in checks:
            if not check[1]:
                print("  FAIL", check)
        return 2
    if readers:
        diagnosis = diagnose.assemble(diagnose.context(sim, trace_dir), readers)
        _merge(out_dir / f"diagnosis_{args.tag}.json", diagnosis)
        failed = [c["name"] for c in diagnosis["checks"] if not c["ok"]]
        print(f"[{args.row_id}] readers {diagnosis['readers']} failed checks {failed}", flush=True)
    return 0


def read(args: argparse.Namespace) -> int:
    """
    Run readers on the trace of a replay that passed its gate.

    The gate record lives in `outputs/`, which every workspace shares, but the trace lives in the scratch directory
    of the code root that replayed it. Nothing is created or merged unless that trace directory exists.

    Returns:
        int: 0 after the readers ran, 2 when there is no passing replay or its trace is not in this code root's
            scratch directory.
    """
    diagnose = _load("observe_diagnose", SCRIPTS / "diagnose.py")
    from srl.diagnosis.readers import ReaderContext, run_readers
    from srl.telemetry.store import JsonlStore

    trace_dir, out_dir = _paths(args.summary, args.row_id)
    gate_path = out_dir / f"fidelity_{args.gate_tag}.json"
    gate = json.loads(gate_path.read_text()) if gate_path.is_file() else None
    if gate is None or not gate["ok"]:
        print(f"No passing fidelity record at {gate_path}, so the trace in {trace_dir} is not known to match the row.")
        return 2
    if not trace_dir.is_dir():
        print(
            f"The trace directory {trace_dir} does not exist, so there is no trace to read. "
            f"This code root scratches under the workspace name {identity.scratch_root().name!r}, and a trace is only "
            "found by the workspace that wrote it. Run read in the same dev workspace as the run that wrote the "
            "trace, through workspace run <workspace>."
        )
        return 2
    diagnose.load_scratch()
    ctx = ReaderContext(
        store=JsonlStore(trace_dir),
        pricer=None,
        tp_by_instance={},
        staleness_horizon=0,
        cfg=SimpleNamespace(kv_blocks=gate["kv_blocks"], block_size=gate["block_size"]),
    )
    section = run_readers(ctx, _names(args.readers))
    diagnosis = {
        "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in section.checks],
        **section.sections,
        "readers": {"ran": section.ran, "skipped": section.skipped},
    }
    _merge(out_dir / f"diagnosis_{args.tag}.json", diagnosis)
    print(f"[{args.row_id}] ran {section.ran} skipped {section.skipped}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "read"):
        sub.choices[name] = sub.add_parser(name)
        sub.choices[name].add_argument("--summary", type=Path, required=True)
        sub.choices[name].add_argument("--row-id", required=True)
        sub.choices[name].add_argument("--readers", default="")
        sub.choices[name].add_argument(
            "--tag", default="base", help="Names fidelity_<tag>.json and diagnosis_<tag>.json."
        )
    sub.choices["run"].add_argument("--probes", default="")
    sub.choices["run"].add_argument("--allow-silent", action="store_true", help="Accept a probe that wrote nothing.")
    sub.choices["read"].add_argument(
        "--gate-tag", required=True, help="The tag of the passing replay whose trace to read."
    )
    args = parser.parse_args(argv)
    return run(args) if args.command == "run" else read(args)


if __name__ == "__main__":
    sys.exit(main())
