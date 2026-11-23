"""Smallest experiment that exercises both arms, every gate, and the rerun contract.

Copy this file, change the point, the arms, and the flags, then run it. It drives the in-process
harness, measures each arm with `collect.measure`, attaches the rerun field each row needs, and
prints the gate verdicts.

Usage, every arm in one workspace:
    python workflow/_shared/scripts/workspace run root -- python workflow/validate/experiments/smoke.py

One side of a comparison across workspaces, gated later by `gates.py combine`, with `--rows-out` under
`outputs/simulate/<experiment>/rows/`:
    python workflow/_shared/scripts/workspace run <workspace> -- python workflow/validate/experiments/smoke.py
        --arms treatment --rows-out outputs/simulate/<experiment>/rows/treatment.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "workflow" / "_shared" / "scripts"))
sys.path.insert(0, str(ROOT / "workflow" / "validate" / "scripts"))

import collect  # noqa: E402
import gates  # noqa: E402
import rerunspec  # noqa: E402
from workspace import identity  # noqa: E402

CAP = 24
"""Per-instance concurrency cap. Zero is unlimited, which thrashes the KV pool here until the run livelocks."""

POINT = {
    "name": "smoke_cv0.5_tau345",
    "cv": 0.5,
    "train_s": 345.0,
    "staleness": 1,
    "mean": 8000,
    "length_cap": 32768,
    "n_versions": 12,
    "batch": 32,
    "group_size": 8,
    "n_instances": 2,
}
ARMS = {
    "control": {"strategy": "inventory_deadline", "strategy_args": {}},
    "treatment": {"strategy": "inventory_deadline", "strategy_args": {"kv_watermark": 0.6}},
}
POINTS = {POINT["name"]: {"n_versions": POINT["n_versions"], "batch_size": POINT["batch"]}}
"""What `gates.judge` needs about every point this experiment runs."""


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build(spec: dict, output_dir: Path | None = None):
    """
    Rebuild one arm of this experiment, optionally with full telemetry.

    Args:
        spec (dict): `{"point": <POINT dict>, "strategy": str, "strategy_args": dict, "cap": int}`.
        output_dir (Path | None): When set, write every telemetry stream here, including
            `instance_detail/*`, which diagnosis needs.

    Returns:
        tuple: An unstarted `Simulator` and the instance count.
    """
    probe = _load("headroom_probe", ROOT / "examples" / "analysis" / "headroom_probe.py")
    fa = probe._load_forecast_accuracy()
    mdt = fa._load_dispersed_trace_module()
    cost_model = fa._composed_cost_model()
    point = probe.Point(**spec["point"])
    regime = probe._regime(
        fa,
        point,
        strategy=spec["strategy"],
        strategy_args=spec["strategy_args"],
        cap=spec.get("cap", 0),
    )
    store = None
    if output_dir is not None:
        from srl.telemetry.store import JsonlStore

        store = JsonlStore(output_dir, overwrite=True)
    sim = fa._build_medium(regime, cost_model, mdt, store)
    return sim, point.n_instances


def _parse(argv: list[str] | None) -> argparse.Namespace:
    """Read which arms to run, and where to write their rows when this process is one side of a comparison."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--arms", help="Comma separated arms to run, for one side of a comparison. Needs --rows-out.")
    parser.add_argument("--rows-out", type=Path, help="Write the rows of --arms here, ungated, for gates.py combine.")
    args = parser.parse_args(argv)
    if (args.arms is None) != (args.rows_out is None):
        parser.error("--arms and --rows-out are given together or not at all.")
    if args.arms is not None:
        args.arms = args.arms.split(",")
        unknown = sorted(set(args.arms) - set(ARMS))
        if unknown:
            parser.error(f"Unknown arms {unknown}, this experiment has {sorted(ARMS)}.")
    return args


def _run_arms(names: list[str], code: dict, digest: str) -> list[dict]:
    """Run `names` at `POINT` in this process and return their rows, each able to be re-run.

    Args:
        names (list[str]): Arms to run.
        code (dict): The identity of the code this process launched.
        digest (str): `rerunspec.driver_digest` of this file, taken before any simulation.

    Returns:
        list[dict]: One row per arm.
    """
    rows, specs = [], {}
    for arm in names:
        spec = {"point": POINT, "cap": CAP, **ARMS[arm]}
        sim, n_instances = build(spec)
        result = sim.run()
        rows.append({"point": POINT["name"], "arm": arm, **collect.measure(sim, result, n_instances)})
        specs[rerunspec.row_id(POINT["name"], arm)] = spec
    return rerunspec.attach(rows, Path(__file__), specs, ROOT, code, digest)


def main(argv: list[str] | None = None) -> int:
    digest = rerunspec.driver_digest(Path(__file__))
    args = _parse(argv)
    code = identity.launched_identity()
    if args.rows_out is not None:
        rows = _run_arms(args.arms, code, digest)
        args.rows_out.parent.mkdir(parents=True, exist_ok=True)
        args.rows_out.write_text(json.dumps({"rows": rows, "points": POINTS}, indent=1))
        print(f"{len(rows)} rows of {args.arms} written to {args.rows_out}.")
        return 0
    judgement = gates.judge(_run_arms(list(ARMS), code, digest), control="control", points=POINTS)
    print(gates.render(judgement))
    if judgement["control_failures"]:
        return 1
    out_dir = ROOT / "outputs" / "simulate" / "validate_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(gates.summary_document(judgement, None), indent=1))
    return 0 if judgement["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
