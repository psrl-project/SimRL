"""Where a run's idle time went, attributed to the request that bound each training step."""

from __future__ import annotations

import dataclasses
from typing import Any

from ..critical_path import decompose
from .base import Reader, ReaderContext, register_reader


@register_reader("attribution")
class Attribution(Reader):
    """Per-step waits, the binding request of each, and the idle time split by that request's phases."""

    keys = (
        "span",
        "train_seconds_total",
        "idle_seconds_total",
        "steps",
        "idle_breakdown_by_binding_phase",
        "binding_decompositions",
    )

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        found = ctx.steps_
        parts = {rid: decompose(line, ctx.pricer, ctx.tp_by_instance) for rid, line in ctx.timelines.items()}
        idle_total = sum(step.idle for step in found)
        binding_shares: dict[str, float] = {}
        for step in found:
            piece = parts.get(step.binding_rid)
            if piece is None or idle_total <= 0:
                continue
            for kind, share in piece.shares().items():
                binding_shares[kind] = binding_shares.get(kind, 0.0) + share * step.idle / idle_total
        return {
            "span": max((step.end for step in found), default=0.0),
            "train_seconds_total": sum(step.train_seconds for step in found),
            "idle_seconds_total": idle_total,
            "steps": [dataclasses.asdict(step) for step in found],
            "idle_breakdown_by_binding_phase": binding_shares,
            "binding_decompositions": {
                str(step.binding_rid): dataclasses.asdict(parts[step.binding_rid])
                for step in found
                if step.binding_rid in parts
            },
        }
