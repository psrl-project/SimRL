"""What the rollout fleet was doing while training waited, and how unevenly it was loaded."""

from __future__ import annotations

import dataclasses
from typing import Any

from ..fleet import idle_windows, instance_imbalance
from .base import Reader, ReaderContext, register_reader


@register_reader("fleet_state")
class FleetState(Reader):
    """Per idle window busy fraction and queue depth, and whole-run load per instance."""

    keys = ("idle_windows", "instance_imbalance")

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        windows = idle_windows(ctx.store, ctx.steps_, ctx.timelines, ctx.staleness_horizon)
        return {
            "idle_windows": [dataclasses.asdict(window) for window in windows],
            "instance_imbalance": [dataclasses.asdict(row) for row in instance_imbalance(ctx.store)],
        }
