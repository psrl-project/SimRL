"""Decide, from numbers alone, whether the analysis agent may take another round of deepening.

A round adds an observation (a reader or a probe), replays, and diagnoses again. Whether it earned
another one is arithmetic on the history, so it is computed here instead of left to judgment.

Usage:
    python workflow/analysis/scripts/deepen.py decide --history outputs/analysis/<exp>/<row>/deepen.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_ROUNDS = 3
MAX_NEW_PROBES = 2
MIN_DROP = 0.05
"""Smallest absolute fall in the unexplained share that earns the next round.

An uncalibrated placeholder. The history in `deepen.json` is what a real value should be set from.
"""
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Whether to continue, and why. `kind` says who is allowed to act on a stop."""

    proceed: bool
    reason: str
    kind: str


def unexplained_share(diagnosis: dict[str, Any]) -> float:
    """
    Return the fraction of idle time whose cause the diagnosis could not pin on a request.

    A step is unresolved when its wait was not explained by its binding request's completion, or when
    no binding request was found to attribute it to. Counting whole steps keeps one idle second from
    being counted twice.

    Args:
        diagnosis (dict): A `diagnosis.json` produced by `diagnose.build`.

    Returns:
        float: Between 0 and 1. Zero when there was no idle time at all.
    """
    steps = diagnosis["steps"]
    total = sum(step["idle"] for step in steps)
    if total <= 0:
        return 0.0
    attributed = set(diagnosis["binding_decompositions"])
    unresolved = sum(
        step["idle"]
        for step in steps
        if step["wait_cause"] == "unexplained" or str(step["binding_rid"]) not in attributed
    )
    return unresolved / total


def decide(history: list[dict[str, Any]]) -> Decision:
    """
    Decide whether another round of deepening is allowed.

    Args:
        history (list[dict]): One entry per finished round, oldest first. Each carries
            `unexplained_share` (float), `fidelity_ok` (bool) and `new_probes` (int, the probes
            added in that round).

    Returns:
        Decision: `kind` is "invalid" when a replay failed its fidelity gate, "cap" for a hard limit,
            "progress" when a round did not reduce the unexplained share enough, and "continue".
            A cap is mechanical and anyone may apply it. A progress stop is a judgment about the
            diagnosis and belongs to the caller's model.
    """
    if not history:
        return Decision(True, "No round has run yet.", "continue")
    last = history[-1]
    if not last["fidelity_ok"]:
        return Decision(
            False, "The last replay disagrees with its row, so its numbers describe another run.", "invalid"
        )
    if len(history) >= MAX_ROUNDS:
        return Decision(False, f"{len(history)} rounds have run, the limit is {MAX_ROUNDS}.", "cap")
    added = sum(entry["new_probes"] for entry in history)
    if added >= MAX_NEW_PROBES:
        return Decision(False, f"{added} probes have been added, the limit is {MAX_NEW_PROBES}.", "cap")
    if last["unexplained_share"] <= 0:
        return Decision(False, "Every idle second is explained.", "progress")
    if len(history) >= 2:
        drop = history[-2]["unexplained_share"] - last["unexplained_share"]
        if drop < MIN_DROP - _EPS:
            return Decision(
                False,
                f"The last round lowered the unexplained share by {drop:.3f}, below {MIN_DROP}.",
                "progress",
            )
    return Decision(True, "The last round made progress.", "continue")


def main(argv: list[str] | None = None) -> int:
    """Print the decision for a history file. Exit 0 to continue, 1 to stop."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    decide_parser = sub.add_parser("decide")
    decide_parser.add_argument("--history", type=Path, required=True)
    args = parser.parse_args(argv)
    history = json.loads(args.history.read_text()) if args.history.is_file() else []
    decision = decide(history)
    print(json.dumps({"proceed": decision.proceed, "reason": decision.reason, "kind": decision.kind}, indent=2))
    return 0 if decision.proceed else 1


if __name__ == "__main__":
    sys.exit(main())
