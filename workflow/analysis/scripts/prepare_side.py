"""Build one side of a prepare.py session: a row, a script, or an existing bundle.

Every `srl`-importing step for a single side lives here, so this module (and only this module)
needs to run pinned to that side's own commit. `prepare.py` orchestrates unpinned and launches
one of these per side.

A bundle this produces or is pointed at always ends up with brief.json and plots/instance_load.png
even if it had neither before: an already-complete bundle is only ever added to, never rebuilt.

Usage:
    python workflow/analysis/scripts/prepare_side.py --row outputs/validate/x/summary.json#kv0.6/base \\
        --out /tmp/simrl_analysis/<workspace>/primary
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "workflow" / "analysis" / "scripts"

_SHARED = str(Path(__file__).resolve().parents[2] / "_shared" / "scripts")
if _SHARED not in sys.path:
    sys.path.insert(0, _SHARED)

from workspace import git as gitwt  # noqa: E402
from workspace import identity as pin  # noqa: E402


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
    """Re-run a validate row with full telemetry, and refuse a bundle that does not match its row."""
    rerun = _load("prepare_rerun", SCRIPTS / "rerun.py")
    from srl.simulator.measure import gated_values
    from srl.telemetry.manifest import write_manifest
    from srl.telemetry.store import JsonlStore
    from srl.visualizer.plots import SimPlotter

    summary_path, row_id = _row(spec)
    row = next(r for r in json.loads(summary_path.read_text())["rows"] if r["row_id"] == row_id)
    sim, result, n_instances = rerun.run(row, root, out_dir / "logs")
    measured = gated_values(sim, result, n_instances)
    bad = [c for c in rerun.fidelity(row, measured) if not c[1]]
    if bad:
        raise RuntimeError(f"The re-run of {row_id} did not reproduce its row: {bad}.")
    SimPlotter(JsonlStore(out_dir / "logs"), out_dir / "plots").plot_instance_load()
    write_manifest(
        out_dir,
        source="sim",
        level="full",
        config=row["rerun"],
        n_instances=n_instances,
        span_s=result.sim_time,
        gated=measured,
        origin=f"{summary_path}#{row_id}",
    )


def _refuse_foreign_script(script: Path, tree: Path) -> None:
    """
    Raise when `script` lies in another checkout of the repository than the pinned `tree`.

    A simulate script roots itself to the checkout it lives in and puts that checkout's `srl` on `PYTHONPATH`, so
    such a script would run the code of its own checkout instead of the pinned one. A script that lies in no
    checkout, such as a file under `/tmp`, carries no checkout of its own and is accepted. Linked worktrees can sit
    inside the main checkout, so the deepest checkout that holds the script is the one it belongs to.
    """
    script, tree = script.resolve(), tree.resolve()
    checkouts = [entry.path.resolve() for entry in gitwt.list_worktrees(tree)]
    holders = [path for path in checkouts if script.is_relative_to(path)]
    if not holders:
        return
    owner = max(holders, key=lambda path: len(path.parts))
    if owner != tree:
        raise ValueError(
            f"The script {script} lies in the checkout {owner}, not in the pinned workspace {tree}: a simulate "
            "script roots itself to its own checkout, so pass that workspace's copy of it."
        )


def _build_from_script(script: Path, overrides: Sequence[str], out_dir: Path, root: Path) -> None:
    """
    Run a simulate script once with full telemetry. It writes its own manifest, logs and plots.

    The script runs with the pinned tree as its working directory, the tree whose `srl` this process imported.
    """
    tree = pin.code_root(root)
    if os.environ.get(pin.ENV_ROOT):
        _refuse_foreign_script(script, tree)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    pieces = [*overrides, env.get("EXTRA_OVERRIDES", ""), f"output_dir={out_dir}", "telemetry.level=full"]
    env["EXTRA_OVERRIDES"] = " ".join(piece for piece in pieces if piece)
    subprocess.run(["bash", str(script)], cwd=tree, env=env, check=True)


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


def build_side(args: argparse.Namespace, root: Path = ROOT) -> dict:
    """
    Build one side's bundle and return its `side.json` payload.

    Output is authoritative: when both a script and an output are given, the output is the
    bundle and the script is only recorded, never run. A script alone is run once. A row is
    replayed and gated against itself.
    """
    from srl.telemetry.manifest import read_manifest

    out_dir = args.out
    if args.output:
        bundle_dir = _build_from_bundle(args.output, args.bundle_source, out_dir)
    elif args.row:
        _build_from_row(args.row, out_dir, root)
        bundle_dir = out_dir
    else:
        _build_from_script(args.script, args.override, out_dir, root)
        bundle_dir = out_dir
    _ensure_brief(bundle_dir)
    _ensure_plot(bundle_dir)
    manifest = read_manifest(bundle_dir)
    # `fingerprint` identifies the code that produced this side's bundle contents, which the bundle's own manifest
    # already records under `code.fingerprint` whenever something recorded one: for a freshly built row or script
    # side that is this invocation's own pin, since `write_manifest` ran inside it, but for a reused `--output`
    # bundle it is whatever code originally built that bundle, which can differ from this invocation's own pin
    # entirely. Prefer it. Fall back to this invocation's own `pin.launched_identity()` only when the manifest
    # carries no code identity at all. A bare CLI invocation (including every test here) with no such manifest
    # fingerprint reports none rather than raising for a case that is not an error.
    manifest_fingerprint = (manifest.get("code") or {}).get("fingerprint")
    if manifest_fingerprint:
        code_fingerprint = manifest_fingerprint
    else:
        pinned = os.environ.get(pin.ENV_ROOT) and os.environ.get(pin.ENV_FINGERPRINT)
        code_fingerprint = pin.launched_identity().get("fingerprint") if pinned else None
    return {
        "bundle": str(bundle_dir),
        "replayable": _zoomable(manifest),
        "script": str(args.script) if args.script else None,
        "fingerprint": code_fingerprint,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--row", help="<summary.json>#<row_id>")
    parser.add_argument(
        "--script",
        type=Path,
        help="A simulate script. It must lie in the pinned workspace or in no checkout, as it roots itself.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bundle-source", choices=("verl", "psrl"))
    parser.add_argument("--override", action="append", default=[], help="Hydra override, repeatable")
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not (args.row or args.script or args.output):
        parser.error("A side needs at least one of --row, --script and --output.")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "side.json").write_text(json.dumps(build_side(args), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
