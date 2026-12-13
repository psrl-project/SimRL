"""Check that each observed rank covers the same complete training step."""

import math

from .blocks import validate_order


def validate_sample(sample: list[dict], world: int, count: int) -> None:
    """Check rank alignment, phase prices and ownership of post-update collectives."""
    if len(sample) != world:
        raise ValueError("Missing aligned physical rank in the window prices.")
    for r, item in enumerate(sample):
        windows = item["windows"]
        validate_order(windows, count)
        for i, window in enumerate(windows):
            x = window["local_ms"]
            if not math.isfinite(x) or x < 0 or (window["phase"] != "sync" and x == 0):
                raise ValueError("Invalid native phase price.")
            if window["pieces"] and i != len(windows) - 1:
                raise ValueError("An inner collective would be double-counted in the outer graph.")
        for call in windows[-1]["pieces"]:
            members = call["members"]
            if (
                not call.get("op")
                or r not in members
                or len(set(members)) != len(members)
                or not set(members) <= set(range(world))
                or any(not math.isfinite(call[k]) or call[k] < 0 for k in ("local_ms", "collective_ms"))
            ):
                raise ValueError("Invalid post-update collective or price.")
