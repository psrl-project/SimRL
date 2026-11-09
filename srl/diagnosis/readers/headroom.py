"""How much span an optimistic counterfactual could still remove, with the assumptions stated."""

from __future__ import annotations

import dataclasses
from typing import Any

from ..bounds import span_solo_all, span_tail_only
from .base import Reader, ReaderContext, register_reader


@register_reader("headroom")
class Headroom(Reader):
    """The three span bounds. Each ignores fleet capacity, so large headroom is necessary, never sufficient."""

    keys = ("bounds",)

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        args = (ctx.timelines, ctx.steps_, ctx.pricer, ctx.tp_by_instance)
        return {
            "bounds": [
                dataclasses.asdict(span_solo_all(*args, charge_reprefill=True)),
                dataclasses.asdict(span_solo_all(*args, charge_reprefill=False)),
                dataclasses.asdict(span_tail_only(*args)),
            ]
        }
