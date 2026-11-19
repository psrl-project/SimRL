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

Usage, where `<commit>` is the commit the row recorded under `code`:
    python workflow/_shared/scripts/workspace.py run --commit <commit> -- \\
        python workflow/analysis/scripts/prepare.py --row outputs/validate/x/summary.json#kv0.6/base \\
        --ref-bundle outputs/analysis/real_run_bundle --out /tmp/simrl_analysis/<workspace>/session1
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "workflow" / "analysis" / "scripts"


def _load(name: str, path: Path):
    """Load a script by path. These scripts are not a package."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Loaded once, from this directory. All the `srl`-importing work for a single side lives in
# `prepare_side`, so it alone can later be launched pinned to that side's own commit. The brief
# diff belongs to the analysis tool's own code, never to either side's commit, so it runs here
# in process rather than through a side's pin.
_prepare_side = _load("prepare_side", SCRIPTS / "prepare_side.py")
_diff_briefs = _load("diff_briefs", SCRIPTS / "diff_briefs.py")

# Kept as module attributes for callers (including existing tests) that reach for a single
# side's build directly rather than through `prepare()`.
_ensure_brief = _prepare_side._ensure_brief
_ensure_plot = _prepare_side._ensure_plot
_build_from_bundle = _prepare_side._build_from_bundle
_zoomable = _prepare_side._zoomable


def _side_args(row: str | None, script: Path | None, output: Path | None, bundle_source: str | None,
               overrides: list[str], out: Path) -> argparse.Namespace:
    return argparse.Namespace(row=row, script=script, output=output, bundle_source=bundle_source,
                               override=overrides, out=out)


def prepare(args: argparse.Namespace, root: Path = ROOT) -> dict:
    """
    Build the primary bundle, the reference bundle if one was given, and their diff.

    Returns:
        dict: the `session.json` payload: `bundle`, `bundle_replayable`, `ref_bundle`,
            `ref_bundle_replayable`, `diff`, `expect`, each a path (as `str`) or `None`.
    """
    args.out.mkdir(parents=True, exist_ok=True)
    side = _prepare_side.build_side(
        _side_args(args.row, args.script, args.bundle, args.bundle_source, args.override, args.out / "bundle"), root
    )

    ref_side = None
    if args.ref_row or args.ref_script or args.ref_bundle:
        ref_side = _prepare_side.build_side(
            _side_args(args.ref_row, args.ref_script, args.ref_bundle, args.ref_bundle_source,
                       args.ref_override, args.out / "ref_bundle"),
            root,
        )

    diff_path = None
    if ref_side is not None:
        diff_path = args.out / "diff.json"
        _diff_briefs.main(["--bundle", side["bundle"], "--ref-bundle", ref_side["bundle"], "--out", str(diff_path)])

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
        "bundle": side["bundle"],
        "bundle_replayable": side["replayable"],
        "ref_bundle": ref_side["bundle"] if ref_side else None,
        "ref_bundle_replayable": ref_side["replayable"] if ref_side else None,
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
