"""Which telemetry streams each logging level writes. Nothing else answers that question."""

from __future__ import annotations

LEVELS = ("off", "standard", "full")

TURNS = "request_turns"
"""Not a file. The park/hold/resume rows of the `request` stream, switched as if they were a stream."""

_STANDARD = frozenset(
    {"instance", "rollout_step", "train", "request", "gateway", "buffer", "transition", "lifecycle", "agent"}
)
_STREAMS = {
    "off": frozenset(),
    "standard": _STANDARD,
    "full": _STANDARD | {"instance_detail", TURNS, "route_decision"},
}


def check_level(level: str) -> str:
    """Return `level`, or raise if it is not one of `LEVELS`."""
    if level not in _STREAMS:
        raise ValueError(f"Unknown telemetry level {level!r}. Choose one of {', '.join(LEVELS)}.")
    return level


def writes(level: str, stream: str) -> bool:
    """Whether a run at `level` writes `stream`. `instance/3` is judged by its family `instance`."""
    return stream.split("/", 1)[0] in _STREAMS[check_level(level)]
