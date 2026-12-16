"""Evaluate repeated decode on the immutable operator order shared by all price coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from srl.cost.graph.operators import OperatorGraph

from .operator_prices import ReplayPrices
from .replica_steps import price_dispatch


@dataclass(frozen=True)
class ReplaySchedule:
    """One schedule per external order, independent of launches, grids and price surfaces."""

    order: OperatorGraph

    @cached_property
    def native(self):
        from srl._engine_cpp import _ReplayPlan

        return _ReplayPlan(self.order.parents, self.order.exits)

    def evaluate(self, prices: ReplayPrices, quote, x, *, cpp_replay=False):
        if prices.topology != self.order.identity:
            raise ValueError("Replay prices belong to a different operator order.")
        weights = prices.weights(x[4:], cpp_replay)
        if cpp_replay and None not in weights:
            return self.native.evaluate(prices.native, weights)
        times = self.order.finish_times(prices.lookup(quote, price_dispatch(x) + x[4:], weights))
        return [t / 1000 for t in times]


def _compile(order):
    return ReplaySchedule(order)
