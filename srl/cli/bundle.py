"""`srl-bundle`: produce or compare a run bundle, without plotting.

A bundle is `<dir>/logs`, an optional `manifest.json`, and `brief.json`. This CLI wraps
`srl.telemetry.brief` (Stage 2) and the Stage 1 log converters, so a bundle can be built or
compared without pulling in `srl.visualizer.plots`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .._logging import setup_logging
from ..telemetry.brief.brief import build_brief, read_brief, write_brief
from ..telemetry.brief.diff import brief_diff
from ..telemetry.manifest import read_manifest, write_manifest
from ..telemetry.psrl_log import PsrlLogLayout, convert_psrl_logs
from ..telemetry.store import JsonlStore
from ..telemetry.verl_log import VerlLogLayout, convert_verl_logs


def _brief(args: argparse.Namespace) -> None:
    bundle_dir = Path(args.dir)
    store = JsonlStore(bundle_dir / "logs")
    manifest = read_manifest(bundle_dir) if (bundle_dir / "manifest.json").is_file() else None
    brief = build_brief(store, manifest=manifest)
    write_brief(bundle_dir, brief)
    present = sorted({name for window in brief["windows"] for name in window["sections"]})
    skipped = sorted({name for window in brief["windows"] for name in window["skipped"]})
    print(f"{len(brief['windows'])} windows, sections present: {', '.join(present) or 'none'}")
    if skipped:
        print(f"  sections skipped (no stream): {', '.join(skipped)}")


def _read_or_build(bundle_dir: Path) -> dict:
    if (bundle_dir / "brief.json").is_file():
        return read_brief(bundle_dir)
    store = JsonlStore(bundle_dir / "logs")
    manifest = read_manifest(bundle_dir) if (bundle_dir / "manifest.json").is_file() else None
    return build_brief(store, manifest=manifest)


def _diff(args: argparse.Namespace) -> None:
    diff = brief_diff(_read_or_build(Path(args.a)), _read_or_build(Path(args.b)))
    text = json.dumps(diff, indent=1, default=str)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


def _convert(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    store = JsonlStore(out_dir / "logs", overwrite=True)
    try:
        if args.source == "psrl":
            summary = convert_psrl_logs(args.raw, store, layout=PsrlLogLayout())
        else:
            summary = convert_verl_logs(args.raw, store, layout=VerlLogLayout())
    finally:
        store.close()
    write_manifest(
        out_dir,
        source=args.source,
        level=None,
        config=None,
        n_instances=len(summary.instance_ids),
        span_s=summary.duration_s,
        gated=None,
        origin=str(args.raw),
    )
    print(
        f"Converted {args.raw} into {out_dir} "
        f"({len(summary.instance_ids)} instances, {summary.duration_s:.1f}s)."
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="srl-bundle", description="Produce or compare a run bundle.")
    sub = parser.add_subparsers(dest="command", required=True)

    brief_parser = sub.add_parser("brief", help="Write brief.json for one bundle.")
    brief_parser.add_argument("dir")
    brief_parser.set_defaults(func=_brief)

    diff_parser = sub.add_parser("diff", help="Compare two bundles' briefs.")
    diff_parser.add_argument("a")
    diff_parser.add_argument("b")
    diff_parser.add_argument("--out", default=None)
    diff_parser.set_defaults(func=_diff)

    convert_parser = sub.add_parser("convert", help="Convert a raw real-run log directory into a bundle.")
    convert_parser.add_argument("source", choices=("verl", "psrl"))
    convert_parser.add_argument("raw")
    convert_parser.add_argument("out")
    convert_parser.set_defaults(func=_convert)

    return parser


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    args = _build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
