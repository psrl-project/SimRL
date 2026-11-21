"""Turn a stated question and one or two sides into a run bundle session ready for the observer.

A side is four facets. The subject needs at least one of the first three; `--output` wins when
more than one is given, so a script's already-produced output can be handed over alongside the
script itself, read but never re-run:

    --row <summary.json>#<row_id>        re-run through rerun.py at full telemetry, on the code of
                                          --workspace
    --script <path.sh> [--override ...]  run once, output_dir and telemetry.level=full injected
                                          through EXTRA_OVERRIDES, in --workspace or root
    --output <dir> [--bundle-source ...] an existing bundle, used as is. A raw verl/psrl
                                          directory (no manifest.json) is converted first

`--question` is required and is recorded in `session.json`, along with `--expect` if one is given.
The reference side mirrors the subject with a `ref-` prefix and is entirely optional.

Each side is built in its own `workspace run` subprocess, in `--workspace`/`--ref-workspace` (`root` by
default). The two sides are independent: nothing here compares their fingerprints, so a question may
legitimately span two workspaces holding very different code. `prepare.py` itself runs unpinned and
imports no `srl`.

Usage, run directly rather than wrapped in `workspace run`:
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
WORKSPACE = ROOT / "workflow" / "_shared" / "scripts" / "workspace"
# Absolute, into the checkout this script lives in. The analysis tool is that checkout's tool, only the `srl` under
# study comes from the side's workspace, through the `PYTHONPATH` that `workspace run` sets.
# `identity.launched_identity` checks only that `srl` came from the pinned tree, so a driver script from here is
# correct rather than refused, and a side can be any workspace.
PREPARE_SIDE = ROOT / "workflow" / "analysis" / "scripts" / "prepare_side.py"
DIFF_BRIEFS = ROOT / "workflow" / "analysis" / "scripts" / "diff_briefs.py"


def _target(workspace: str | None) -> list[str]:
    """The `workspace run` target for one side: its named dev workspace, or the main checkout."""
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
    workspace = get("workspace") or "root"
    finished = subprocess.run(
        [sys.executable, str(WORKSPACE), "--root", str(root), "run", *_target(get("workspace")), "--", *command],
        cwd=root,
        check=False,
    )
    if finished.returncode:
        # The side's own stderr, above this line, says why. A second traceback here would only bury it.
        subject = get("row") or get("script") or get("output")
        raise SystemExit(
            f"The {side} side {subject} failed in workspace {workspace} with exit code {finished.returncode}."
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

    The two sides are built independently and no check compares their fingerprints: analysis never
    claims a speedup, so comparing two codebases here cannot produce an unguarded performance
    claim. `identity.same_code` still runs inside each side, against that side's own code.

    Args:
        args (argparse.Namespace): Parsed arguments, both sides' facets plus `question`, `expect`
            and `out`.
        root (Path): Any checkout of the repository, forwarded to `workspace --root`.

    Returns:
        dict: the `session.json` payload: `question`, `bundle`, `bundle_replayable`,
            `bundle_script`, `bundle_workspace`, `bundle_fingerprint`, the same six with a `ref_`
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
        "bundle_workspace": args.workspace or "root",
        "bundle_fingerprint": subject["fingerprint"],
        "ref_bundle": ref["bundle"] if ref else None,
        "ref_bundle_replayable": ref["replayable"] if ref else None,
        "ref_bundle_script": ref["script"] if ref else None,
        "ref_bundle_workspace": (args.ref_workspace or "root") if ref else None,
        "ref_bundle_fingerprint": ref["fingerprint"] if ref else None,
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
    parser.add_argument(
        f"{p}script",
        type=Path,
        help="A simulate script. It must lie in the side's workspace or in no checkout, as it roots itself.",
    )
    parser.add_argument(f"{p}output", type=Path)
    parser.add_argument(f"{p}bundle-source", choices=("verl", "psrl"))
    parser.add_argument(f"{p}override", action="append", default=[], help="Hydra override, repeatable")


def _build_parser() -> argparse.ArgumentParser:
    # allow_abbrev=False: argparse's default prefix matching would otherwise silently absorb a
    # retired flag like `--bundle` onto `--bundle-source` (the only remaining flag it is an
    # unambiguous prefix of), producing a confusing "invalid choice" error about `--bundle-source`
    # instead of a clear "unrecognized arguments: --bundle ...". `identity.py` and the `workspace` command make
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

    Each side's subprocess runs with that side's own pinned tree as its `cwd` (`identity.launch`), not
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
    path_part, _, row_id = spec.partition("#")
    if not row_id:
        raise ValueError(f"{spec!r} must be '<summary.json>#<row_id>'.")
    return f"{Path(path_part).resolve()}#{row_id}"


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
