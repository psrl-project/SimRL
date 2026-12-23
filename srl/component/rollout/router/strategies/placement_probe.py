"""An instrument, not a policy: reproduce the default placement and count what the router saw.

`request_num_balance` chooses the instance with the fewest active requests, and this strategy
makes the same choice. What it adds is a record of the decision problem itself — how many
candidates there were, how far into the current publish cycle the placement fell, and what each
candidate would have hit — because a per-request scoring rule can only matter where there was a
choice to make.

The counts live here rather than in the decision trace: `Simulator._fold_route_decision` reads
only `branch`, `best_hit_tokens` and `chosen_matched_tokens` and drops every other key, so a
trace alone cannot carry a measurement into `RouteDecisionStats`. `last_decision` is still set,
so a probe run's `RouteDecisionStats` stays comparable with any other arm's.

`observe_train_cycle` is called from `Simulator._publish_weights`, before the abort, stage and
dispatch that follow a weight update, which is where the largest discretionary placement burst of
a step begins.

`prefix_hit_tokens` is read through `InstanceView`, which both backends build identically, so
this runs on the C++ engine.
"""

from __future__ import annotations

from ...engine import InstanceView, Request
from ..strategy import register_strategy


@register_strategy("placement_probe")
class PlacementProbe:
    """`request_num_balance`'s choice, plus a histogram of the decision problem."""

    name = "placement_probe"
    python_engine_only = False

    def __init__(self) -> None:
        self.last_decision: dict | None = None
        self._placements = 0
        self._multi_candidate = 0
        self._candidate_histogram: dict[int, int] = {}
        self._publishes = 0
        self._since_publish = 0
        self._since_publish_histogram: dict[int, int] = {}
        self._max_in_cycle = 0
        self._zero_best_hit = 0
        self._best_hit_tokens_total = 0

    def select(self, req: Request, candidates: list[InstanceView]) -> int:
        """Pick the candidate with the fewest active requests, ties to the lowest index."""
        self._placements += 1
        self._since_publish += 1
        self._max_in_cycle = max(self._max_in_cycle, self._since_publish)
        self._candidate_histogram[len(candidates)] = (
            self._candidate_histogram.get(len(candidates), 0) + 1
        )
        self._since_publish_histogram[self._since_publish] = (
            self._since_publish_histogram.get(self._since_publish, 0) + 1
        )
        if len(candidates) >= 2:
            self._multi_candidate += 1

        hits = [view.prefix_hit_tokens(req) for view in candidates]
        best_hit = max(hits, default=0)
        if best_hit == 0:
            self._zero_best_hit += 1
        self._best_hit_tokens_total += best_hit

        chosen = min(range(len(candidates)), key=lambda i: (candidates[i].n_active, i))
        self.last_decision = {
            "branch": "no_score_fallback",
            "best_hit_tokens": best_hit,
            "chosen_matched_tokens": hits[chosen],
            "n_candidates": len(candidates),
            "placements_since_publish": self._since_publish,
        }
        return chosen

    def observe_train_cycle(self, train_version: int, t: float) -> None:
        """A weight version was published; the next placement opens a new cycle."""
        self._publishes += 1
        self._since_publish = 0

    def stats(self) -> dict:
        """What this run's placements looked like. Read after `Simulator.run()`."""
        return {
            "placements": self._placements,
            "multi_candidate": self._multi_candidate,
            "candidate_histogram": dict(self._candidate_histogram),
            "publishes": self._publishes,
            "placements_since_publish_histogram": dict(self._since_publish_histogram),
            "max_placements_in_one_cycle": self._max_in_cycle,
        }

    def hit_stats(self) -> dict:
        """What the candidates would have hit. Read after `Simulator.run()`."""
        return {
            "placements": self._placements,
            "placements_with_zero_best_hit": self._zero_best_hit,
            "best_hit_tokens_total": self._best_hit_tokens_total,
        }
