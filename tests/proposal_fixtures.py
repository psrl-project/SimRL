"""Shared helpers for the proposal test modules."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workflow" / "proposal" / "scripts"))


def given_record(workspace: str = "ws-a", **changes) -> dict:
    """Return a record a person could hand to `open`, with `changes` laid over it."""
    record = {
        "mode": "interactive",
        "kind": "performance",
        "workspace": workspace,
        "source": {"user": "Route long requests away from a full instance."},
        "motivation": "Long requests queue behind a full instance.",
        "mechanism": "Admission no longer waits on the fullest instance.",
        "change": "Add a router strategy that skips the fullest instance.",
        "scope": ["srl/policy/**"],
        "flag": {"key": "rollout.router.strategy", "off": "base", "on": "skip_full"},
        "default_path": {"claim": "identical", "reason": "The default strategy is untouched."},
        "prediction": {
            "metric": "span",
            "direction": "decrease",
            "min_relative_change": 0.02,
            "control": "base",
            "treatment": "head_on",
            "points": ["p1"],
            "unchanged": ["p2"],
            "unchanged_tolerance": 0.01,
        },
        "refutes_if": "Span does not fall at p1, or it moves at p2.",
        "points": ["p1", "p2"],
        "mechanism_signature": {"text": "Fewer admissions wait on the fullest instance."},
        "risks": ["A cold instance takes too much work."],
        "complexity": "One comparison per admission.",
        "prior": None,
        "tests": ["tests"],
    }
    record.update(changes)
    return record
