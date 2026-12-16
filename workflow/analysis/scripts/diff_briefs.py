"""Diff two finished briefs. Runs on the main checkout, not on either side's commit.

A brief diff reads two completed brief.json files and belongs to the analysis rather than to
either run under study, so it is built with the analysis tool's own code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--ref-bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    from srl.telemetry.brief.brief import read_brief
    from srl.telemetry.brief.diff import brief_diff

    diff = brief_diff(read_brief(args.bundle), read_brief(args.ref_bundle))
    args.out.write_text(json.dumps(diff, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
