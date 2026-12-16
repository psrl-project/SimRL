"""Check a reviewer's contracts against the record, and, given a validate summary, whether every contract holds.

Usage:
    python workflow/proposal/reviewer/scripts/review.py check --record <record.json> --contracts <contracts.json>
        [--summary <summary.json>]

Exit 0 when the document is usable and, with a summary, every contract holds. Exit 1 when a contract does not hold.
Exit 2 when a document is malformed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from proposal import contracts  # noqa: E402
from proposal import record as record_module  # noqa: E402
from proposal.errors import ProposalError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    checker = commands.add_parser("check")
    checker.add_argument("--record", type=Path, required=True)
    checker.add_argument("--contracts", type=Path, required=True)
    checker.add_argument("--summary", type=Path)
    args = parser.parse_args(argv)
    try:
        record = json.loads(args.record.read_text())
        document = json.loads(args.contracts.read_text())
        summary = json.loads(args.summary.read_text()) if args.summary else None
    except (OSError, ValueError) as error:
        print(f"review: {error}", file=sys.stderr)
        return 2
    try:
        if not isinstance(record, dict):
            found = ["A record is a JSON object."]
        else:
            found = record_module.problems(record, opened=True)
        if found:
            print("\n".join(found), file=sys.stderr)
            return 2
        found = contracts.problems(document, record)
        if found:
            print("\n".join(found), file=sys.stderr)
            return 2
        if summary is None:
            print("The contracts are usable.")
            return 0
        outcome = contracts.check(document, summary)
    except ProposalError as error:
        print(f"review: {error}", file=sys.stderr)
        return 2
    print(json.dumps(outcome, indent=1))
    return 0 if outcome["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
