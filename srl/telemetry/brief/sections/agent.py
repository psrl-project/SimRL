"""The agent-proxy brief section. `n_held`/`continues`/`hangs` are `None` throughout when the
source run's `agent` stream never knew them (a converted real run), the same null propagation
the `instance_load` figure already uses, never a guessed 0.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...store import JsonlStore
from ..base import BriefSection, cached_events, register_brief_section, segment_to_dict
from ..segments import cut_segments, delta, fixed_bins, integrate

if TYPE_CHECKING:
    from ..windows import TrainWindow


def _events(store: JsonlStore) -> list[dict]:
    return cached_events(store, ("agent",), lambda: sorted(store.iter("agent"), key=lambda r: r["t"]))


def _band(event: dict) -> tuple[str, ...]:
    in_tool = "in_tool>0" if event["n_in_tool"] > 0 else "in_tool=0"
    held = "held=unknown" if event["n_held"] is None else ("held>0" if event["n_held"] > 0 else "held=0")
    return (in_tool, held)


def _numbers_fn(knows_held: bool):
    def numbers(events, t0, t1) -> dict:
        width = t1 - t0
        mean_in_tool = integrate(events, t0, t1, lambda e: e["n_in_tool"])
        returns_per_s = delta(events, t0, t1, lambda e: e["returns"]) / width if width else 0.0
        if not knows_held:
            return {
                "mean_in_tool": mean_in_tool, "returns_per_s": returns_per_s,
                "mean_held": None, "continues_per_s": None, "hangs": None, "mean_hold_s": None,
            }
        mean_held = integrate(events, t0, t1, lambda e: e["n_held"] or 0)
        continues = delta(events, t0, t1, lambda e: e["continues"] or 0)
        continues_per_s = continues / width if width else 0.0
        # Little's law: mean person-seconds held, divided by the rate sessions left that state,
        # is the mean time one session spent held.
        mean_hold_s = mean_held / continues_per_s if continues_per_s else 0.0
        return {
            "mean_in_tool": mean_in_tool, "returns_per_s": returns_per_s, "mean_held": mean_held,
            "continues_per_s": continues_per_s, "hangs": delta(events, t0, t1, lambda e: e["hangs"] or 0),
            "mean_hold_s": mean_hold_s,
        }

    return numbers


@register_brief_section("agent")
class Agent(BriefSection):
    requires = ("agent",)

    def read(self, store: JsonlStore, window: TrainWindow, thresholds: dict) -> dict:
        events = _events(store)
        knows_held = any(e["n_held"] is not None for e in events)
        numbers_fn = _numbers_fn(knows_held)
        min_segment_s = thresholds.get("min_segment_s", 1.0)
        n_bins = thresholds.get("n_bins", 10)
        segs = cut_segments(
            events, window.t0, window.t1, band_fn=_band, numbers_fn=numbers_fn, min_segment_s=min_segment_s,
        )
        return {
            "segments": [segment_to_dict(s) for s in segs],
            "bins": fixed_bins(events, window.t0, window.t1, n_bins=n_bins, numbers_fn=numbers_fn),
        }
