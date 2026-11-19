"""Turn a stated question and one or two sides into a run bundle session ready for the observer.

A side is four facets. The subject needs at least one of the first three; `--output` wins when
more than one is given, so a script's already-produced output can be handed over alongside the
script itself, read but never re-run:

    --row <summary.json>#<row_id>        replay through replay.py, full telemetry, pinned to the
                                          commit the row recorded under `code`
    --script <path.sh> [--override ...]  run once, output_dir and telemetry.level=full injected
                                          through EXTRA_OVERRIDES, in --workspace or root
    --output <dir> [--bundle-source ...] an existing bundle, used as is. A raw verl/psrl
                                          directory (no manifest.json) is converted first

`--question` is required and is recorded in `session.json`, along with `--expect` if one is given.
The reference side mirrors the subject with a `ref-` prefix and is entirely optional.

Each side is built in its own `workspace.py run` subprocess, pinned to the commit a row names, or
to `--workspace`/`--ref-workspace` (`root` by default). The two sides are pinned fully
independently: nothing here compares their commits, so a question may legitimately span two
different codebases. prepare.py itself runs unpinned and imports no `srl`.

Usage, run directly rather than wrapped in `workspace.py run`:
    python workflow/analysis/scripts/prepare.py \\
        --row outputs/validate/x/summary.json#kv0.6/base \\
        --ref-output outputs/analysis/real_run_bundle \\
        --question "why is the span long" --out /tmp/simrl_analysis/<workspace>/session1
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORKSPACE = ROOT / "workflow" / "_shared" / "scripts" / "workspace.py"
# Relative to the repository root, not absolute: `pin.launch` runs a side's command with its cwd
# set to the pinned tree, so a relative path resolves to that tree's own copy of the script. An
# absolute path built from this checkout would instead load `prepare_side.py` from here, which in
# turn would import `pin` and `gitwt` from here too (their own sys.path setup is file-relative),
# outside the pinned tree, and `pin.launched_identity` refuses exactly that.
PREPARE_SIDE = Path("workflow", "analysis", "scripts", "prepare_side.py")
DIFF_BRIEFS = Path("workflow", "analysis", "scripts", "diff_briefs.py")


def _row(spec: str) -> tuple[Path, str]:
    """Split a row spec `<summary.json>#<row_id>` in two. Imports nothing, unlike `prepare_side._row`."""
    path_part, _, row_id = spec.partition("#")
    if not row_id:
        raise ValueError(f"{spec!r} must be '<summary.json>#<row_id>'.")
    return Path(path_part), row_id


def _target(workspace: str | None, row: str | None) -> list[str]:
    """
    The `workspace.py run` target flags for one side.

    A row carries the commit it was recorded on, so a row side pins itself and needs no named
    workspace. Anything else runs in the named dev workspace, or on a snapshot of the main
    checkout when no workspace was named.
    """
    if row:
        summary_path, row_id = _row(row)
        rows = json.loads(Path(summary_path).read_text())["rows"]
        commit = next(r for r in rows if r["row_id"] == row_id)["code"]["commit"]
        return ["--commit", commit]
    return [workspace or "root"]


def _run_side(side: str, args: argparse.Namespace, out_dir: Path, root: Path) -> dict:
    """Build one side in its own pinned subprocess, and return its `side.json` payload."""
    get = (lambda name: getattr(args, f"ref_{name}")) if side == "ref" else (lambda name: getattr(args, name))
    command = [sys.executable, str(PREPARE_SIDE), "--out", str(out_dir)]
    for name, flag in (("row", "--row"), ("script", "--script"), ("output", "--output"),
                        ("bundle_source", "--bundle-source")):
        value = get(name)
        if value:
            command += [flag, str(value)]
    for override in get("override"):
        command += ["--override", override]
    subprocess.run(
        [sys.executable, str(WORKSPACE), "--root", str(root), "run", *_target(get("workspace"), get("row")),
         "--", *command],
        cwd=root, check=True,
    )
    return json.loads((out_dir / "side.json").read_text())


def _write_expect(args: argparse.Namespace) -> str | None:
    """Write `--expect` to `expect.txt` under `args.out` and return its path, or None if there was none."""
    if not args.expect:
        return None
    maybe_file = Path(args.expect)
    try:
        is_file = maybe_file.is_file()
    except OSError:
        # A literal expectation can be arbitrarily long prose. A path lookup on a string that long
        # (or otherwise not representable as a path on this filesystem) raises instead of
        # returning False, so a long expectation would crash here unguarded.
        is_file = False
    text = maybe_file.read_text() if is_file else args.expect
    expect_path = args.out / "expect.txt"
    expect_path.write_text(text)
    return str(expect_path)


def prepare(args: argparse.Namespace, root: Path = ROOT) -> dict:
    """
    Build each side in its own pinned subprocess, diff them, and write `session.json`.

    The two sides are pinned independently and no check compares their commits: analysis never
    claims a speedup, so comparing two codebases here cannot produce an unguarded performance
    claim. `pin.require_same_code` still runs inside each side, against that side's own commit.

    Args:
        args (argparse.Namespace): Parsed arguments, both sides' facets plus `question`, `expect`
            and `out`.
        root (Path): Any checkout of the repository, forwarded to `workspace.py --root`.

    Returns:
        dict: the `session.json` payload: `question`, `bundle`, `bundle_replayable`,
            `bundle_script`, `bundle_workspace`, `bundle_commit`, the same six with a `ref_`
            prefix (each `None` when there is no reference side), `diff` and `expect`, each a
            path (as `str`) or `None`.
    """
    args.out.mkdir(parents=True, exist_ok=True)
    subject = _run_side("subject", args, args.out / "bundle", root)

    ref = None
    if args.ref_row or args.ref_script or args.ref_output:
        ref = _run_side("ref", args, args.out / "ref_bundle", root)

    diff_path = None
    if ref is not None:
        diff_path = args.out / "diff.json"
        subprocess.run(
            [sys.executable, str(WORKSPACE), "--root", str(root), "run", "root", "--",
             sys.executable, str(DIFF_BRIEFS),
             "--bundle", subject["bundle"], "--ref-bundle", ref["bundle"], "--out", str(diff_path)],
            cwd=root, check=True,
        )

    session = {
        "question": args.question,
        "bundle": subject["bundle"],
        "bundle_replayable": subject["replayable"],
        "bundle_script": subject["script"],
        # A row side pins itself to the commit it recorded (see `_target`), ignoring `--workspace`
        # entirely, so a named workspace is never this side's real provenance. "row" says so
        # instead of echoing a `--workspace` value (or the "root" default) that did not govern it.
        "bundle_workspace": "row" if args.row else (args.workspace or "root"),
        "bundle_commit": subject["commit"],
        "ref_bundle": ref["bundle"] if ref else None,
        "ref_bundle_replayable": ref["replayable"] if ref else None,
        "ref_bundle_script": ref["script"] if ref else None,
        "ref_bundle_workspace": (("row" if args.ref_row else (args.ref_workspace or "root")) if ref else None),
        "ref_bundle_commit": ref["commit"] if ref else None,
        "diff": str(diff_path) if diff_path else None,
        "expect": _write_expect(args),
    }
    (args.out / "session.json").write_text(json.dumps(session, indent=1))
    return session


def _add_side(parser: argparse.ArgumentParser, *, ref: bool) -> None:
    """Add one side's four facets, plus how it is built."""
    p = "--ref-" if ref else "--"
    parser.add_argument(f"{p}workspace", help="Dev workspace name, or 'root'")
    parser.add_argument(f"{p}row", help="<summary.json>#<row_id>")
    parser.add_argument(f"{p}script", type=Path)
    parser.add_argument(f"{p}output", type=Path)
    parser.add_argument(f"{p}bundle-source", choices=("verl", "psrl"))
    parser.add_argument(f"{p}override", action="append", default=[], help="Hydra override, repeatable")


def _build_parser() -> argparse.ArgumentParser:
    # allow_abbrev=False: argparse's default prefix matching would otherwise silently absorb a
    # retired flag like `--bundle` onto `--bundle-source` (the only remaining flag it is an
    # unambiguous prefix of), producing a confusing "invalid choice" error about `--bundle-source`
    # instead of a clear "unrecognized arguments: --bundle ...". `pin.py` and `workspace.py` make
    # the same choice for the same reason.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    _add_side(parser, ref=False)
    parser.add_argument("--question", required=True,
                         help="What you want explained. Recorded in session.json and given to both subagents.")
    parser.add_argument("--expect", help="What you thought the result would be. Literal text, or a path to a file.")
    _add_side(parser, ref=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def _resolve_paths(args: argparse.Namespace) -> None:
    """Resolve every path-shaped argument to absolute, in place.

    Each side's subprocess runs with that side's own pinned tree as its `cwd` (`pin.launch`), not
    this orchestrator's `cwd`, so a relative path means a different place depending on which side
    resolves it. Resolving here, right after parsing and before any side is pinned, gives every
    side one unambiguous location regardless of whose tree it executes in.
    """
    args.out = args.out.resolve()
    for name in ("script", "output", "ref_script", "ref_output"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    for name in ("row", "ref_row"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, _resolve_row(value))


def _resolve_row(spec: str) -> str:
    """Resolve the path portion of a `<summary.json>#<row_id>` spec to absolute, row id unchanged."""
    path, row_id = _row(spec)
    return f"{path.resolve()}#{row_id}"


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _resolve_paths(args)
    if not (args.row or args.script or args.output):
        parser.error("The subject side needs at least one of --row, --script and --output.")
    session = prepare(args)
    print(json.dumps(session, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
