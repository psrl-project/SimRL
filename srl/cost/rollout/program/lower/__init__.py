"""Physical lowering for the vLLM rollout program."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rebinding:
    """A candidate and its timing evidence before the common coverage and submission checks."""

    graph: dict
    labels: dict
    prices: dict
    choices: tuple[int, ...]
    evidence: dict
    held_out: dict | None = None
