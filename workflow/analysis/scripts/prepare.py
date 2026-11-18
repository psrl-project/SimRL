"""Turn a row, a script, or an existing bundle into a run bundle ready for the observer.

Three entry-point kinds, each optionally paired with a reference in the same three kinds, or a
written expectation:

    --row <summary.json>#<row_id>      replay through replay.py, full telemetry
    --script <path.sh> [--override ...]  run once, output_dir and telemetry.level=full injected
                                          through EXTRA_OVERRIDES
    --bundle <dir>                     use as is. A raw verl/psrl directory is converted first

A bundle this produces or is pointed at always ends up with brief.json and plots/instance_load.png
even if it had neither before: an already-complete bundle is only ever added to, never rebuilt. A
single run with no reference stays possible: pass only the primary entry point.

Usage:
    python workflow/analysis/scripts/prepare.py --row outputs/validate/x/summary.json#kv0.6/base \\
        --ref-bundle outputs/analysis/real_run_bundle --out /tmp/simrl_analysis/<workspace>/session1
"""

from __future__ import annotations

import sys
from pathlib import Path

# Running this file directly puts its own directory at sys.path[0], which would shadow the standard library
# `select` module with the sibling select.py and break the imports below.
sys.path = [entry for entry in sys.path if entry not in ("", str(Path(__file__).resolve().parent))]

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from collections.abc import Sequence  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "workflow" / "analysis" / "scripts"


def _load(name: str, path: Path):
    """Load a script by path. These scripts are not a package."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _row(spec: str) -> tuple[Path, str]:
    path_part, _, row_id = spec.partition("#")
    if not row_id:
        raise ValueError(f"{spec!r} must be '<summary.json>#<row_id>'.")
    return Path(path_part), row_id


def _build_from_row(spec: str, out_dir: Path, root: Path) -> None:
    """Replay a validate row with full telemetry, and refuse a bundle that does not match its row."""
    replay = _load("prepare_replay", SCRIPTS / "replay.py")
    from srl.simulator.measure import gated_values
    from srl.telemetry.manifest import write_manifest
    from srl.telemetry.store import JsonlStore
    from srl.visualizer.plots import SimPlotter

    summary_path, row_id = _row(spec)
    row = next(r for r in json.loads(summary_path.read_text())["rows"] if r["row_id"] == row_id)
    sim, result, n_instances = replay.run(row, root, out_dir / "logs")
    measured = gated_values(sim, result, n_instances)
    bad = [c for c in replay.fidelity(row, measured) if not c[1]]
    if bad:
        raise RuntimeError(f"Replay of {row_id} did not reproduce its row: {bad}.")
    SimPlotter(JsonlStore(out_dir / "logs"), out_dir / "plots").plot_instance_load()
    write_manifest(
        out_dir,
        source="sim",
        level="full",
        config=row["replay"],
        n_instances=n_instances,
        span_s=result.sim_time,
        gated=measured,
        origin=f"{summary_path}#{row_id}",
    )


def _build_from_script(script: Path, overrides: Sequence[str], out_dir: Path, root: Path) -> None:
    """Run a simulate script once with full telemetry. It writes its own manifest, logs and plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    pieces = [*overrides, env.get("EXTRA_OVERRIDES", ""), f"output_dir={out_dir}", "telemetry.level=full"]
    env["EXTRA_OVERRIDES"] = " ".join(piece for piece in pieces if piece)
    subprocess.run(["bash", str(script)], cwd=root, env=env, check=True)


def _build_from_bundle(bundle_dir: Path, source: str | None, out_dir: Path) -> Path:
    """Use a bundle as is. A raw verl/psrl directory (no manifest.json) is converted into `out_dir`."""
    if (bundle_dir / "manifest.json").is_file():
        return bundle_dir
    if source is None:
        raise ValueError(f"{bundle_dir} has no manifest.json. Pass a bundle source to convert it.")
    from srl.telemetry.manifest import write_manifest
    from srl.telemetry.psrl_log import PsrlLogLayout, convert_psrl_logs
    from srl.telemetry.store import JsonlStore
    from srl.telemetry.verl_log import VerlLogLayout, convert_verl_logs

    store = JsonlStore(out_dir / "logs", overwrite=True)
    try:
        if source == "psrl":
            summary = convert_psrl_logs(bundle_dir, store, layout=PsrlLogLayout())
        else:
            summary = convert_verl_logs(bundle_dir, store, layout=VerlLogLayout())
    finally:
        store.close()
    write_manifest(
        out_dir, source=source, level=None, config=None,
        n_instances=len(summary.instance_ids), span_s=summary.duration_s, gated=None, origin=str(bundle_dir),
    )
    return out_dir


def _ensure_brief(bundle_dir: Path) -> dict:
    """Read a bundle's brief, building and writing one in place first if it has none yet."""
    from srl.telemetry.brief.brief import build_brief, read_brief, write_brief
    from srl.telemetry.manifest import read_manifest
    from srl.telemetry.store import JsonlStore

    if (bundle_dir / "brief.json").is_file():
        return read_brief(bundle_dir)
    manifest = read_manifest(bundle_dir) if (bundle_dir / "manifest.json").is_file() else None
    brief = build_brief(JsonlStore(bundle_dir / "logs"), manifest=manifest)
    write_brief(bundle_dir, brief)
    return brief


def _ensure_plot(bundle_dir: Path) -> None:
    """Draw `instance_load.png` in place first if the bundle has none yet."""
    from srl.telemetry.store import JsonlStore
    from srl.visualizer.plots import SimPlotter

    if (bundle_dir / "plots" / "instance_load.png").is_file():
        return
    SimPlotter(JsonlStore(bundle_dir / "logs"), bundle_dir / "plots").plot_instance_load()


def _zoomable(manifest: dict) -> bool:
    """Whether `zoom.py` can rebuild a simulator from this bundle's manifest."""
    return manifest["source"] == "sim" and manifest.get("config") is not None


def _one(row: str | None, script: Path | None, bundle: Path | None, out_dir: Path,
         bundle_source: str | None, overrides: Sequence[str], root: Path) -> Path:
    if row:
        _build_from_row(row, out_dir, root)
        return out_dir
    if script:
        _build_from_script(script, overrides, out_dir, root)
        return out_dir
    return _build_from_bundle(bundle, bundle_source, out_dir)


def prepare(args: argparse.Namespace, root: Path = ROOT) -> dict:
    """
    Build the primary bundle, the reference bundle if one was given, and their diff.

    Returns:
        dict: the `session.json` payload: `bundle`, `bundle_replayable`, `ref_bundle`,
            `ref_bundle_replayable`, `diff`, `expect`, each a path (as `str`) or `None`.
    """
    from srl.telemetry.brief.brief import read_brief
    from srl.telemetry.brief.diff import brief_diff
    from srl.telemetry.manifest import read_manifest

    args.out.mkdir(parents=True, exist_ok=True)
    bundle_dir = _one(args.row, args.script, args.bundle, args.out / "bundle",
                       args.bundle_source, args.override, root)
    _ensure_brief(bundle_dir)
    _ensure_plot(bundle_dir)

    ref_dir = None
    if args.ref_row or args.ref_script or args.ref_bundle:
        ref_dir = _one(args.ref_row, args.ref_script, args.ref_bundle, args.out / "ref_bundle",
                        args.ref_bundle_source, args.ref_override, root)
        _ensure_brief(ref_dir)
        _ensure_plot(ref_dir)

    diff_path = None
    if ref_dir is not None:
        diff = brief_diff(read_brief(bundle_dir), read_brief(ref_dir))
        diff_path = args.out / "diff.json"
        diff_path.write_text(json.dumps(diff, indent=1, default=str))

    expect_path = None
    if args.expect:
        maybe_file = Path(args.expect)
        try:
            is_file = maybe_file.is_file()
        except OSError:
            # A literal expectation can be arbitrarily long prose. A path lookup on a string
            # that long (or otherwise not representable as a path on this filesystem) raises
            # instead of returning False, so a long expectation would crash here unguarded.
            is_file = False
        text = maybe_file.read_text() if is_file else args.expect
        expect_path = args.out / "expect.txt"
        expect_path.write_text(text)

    session = {
        "bundle": str(bundle_dir),
        "bundle_replayable": _zoomable(read_manifest(bundle_dir)),
        "ref_bundle": str(ref_dir) if ref_dir else None,
        "ref_bundle_replayable": _zoomable(read_manifest(ref_dir)) if ref_dir else None,
        "diff": str(diff_path) if diff_path else None,
        "expect": str(expect_path) if expect_path else None,
    }
    (args.out / "session.json").write_text(json.dumps(session, indent=1))
    return session


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    primary = parser.add_mutually_exclusive_group(required=True)
    primary.add_argument("--row", help="<summary.json>#<row_id>")
    primary.add_argument("--script", type=Path)
    primary.add_argument("--bundle", type=Path)
    parser.add_argument("--bundle-source", choices=("verl", "psrl"))
    parser.add_argument("--override", action="append", default=[], help="Hydra override, repeatable")

    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--ref-row")
    reference.add_argument("--ref-script", type=Path)
    reference.add_argument("--ref-bundle", type=Path)
    reference.add_argument("--expect", help="Literal text, or a path to a file holding it")
    parser.add_argument("--ref-bundle-source", choices=("verl", "psrl"))
    parser.add_argument("--ref-override", action="append", default=[])

    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    session = prepare(args)
    print(json.dumps(session, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
