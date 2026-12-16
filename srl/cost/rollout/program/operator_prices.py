"""Bind fixed operator times and context-dependent price surfaces to an existing order."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from srl.cost.graph.cost_table import OperatorCostTable
from srl.cost.graph.operators import OperatorGraph, OperatorTime

from .replay_pricing import checked_price
from .replica_steps import dispatch_key, price_dispatch


@dataclass(frozen=True)
class PriceBinding:
    """Bind one immutable operator order to its physical evidence."""

    order: OperatorGraph
    groups: tuple[tuple[int, ...], ...]
    releases: tuple[tuple[tuple[int, int, int], ...], ...] | None

    @property
    def identity(self):
        return self.order.identity

    def price_pairs(self, packets, values, offsets):
        """Compose serial service without dropping any internal host release."""
        if offsets is not None and self.releases is None:
            raise ValueError("A priced submission needs the matching launch positions.")
        for group in self.groups:
            service = finish = 0.0
            for i in group:
                cells = packets[i]
                if len(cells) == 1:
                    pid, grid = cells[0]
                    duration = values[pid, tuple(grid)]
                else:
                    duration = min(values[k, tuple(grid)] for k, grid in cells)
                submitted = 0.0
                if offsets is not None:
                    for rank, first, last in self.releases[i]:
                        finish = max(finish, offsets[rank][first])
                        submitted = max(submitted, offsets[rank][last])
                finish = max(submitted, finish + duration)
                service += duration
            yield service, finish

    def times(self, packets, values, offsets):
        """Materialize named operator prices only for preparation or replay compilation."""
        return (OperatorTime(*pair) for pair in self.price_pairs(packets, values, offsets))


class RolloutOperatorTable(OperatorCostTable):
    """Own fixed, transient and context-dependent prices for one public order."""

    def __init__(self, order):
        super().__init__(range(len(order.parents)), 1, unit="us", topology=order.identity)
        self.surfaces = {}

    def bind(self, binding, cells, values, offsets, *, retain=None):
        if binding.identity != self.topology:
            raise ValueError("Price binding belongs to a different operator order.")
        service, earliest = zip(*binding.price_pairs(cells, values, offsets), strict=True)
        if retain is None:
            return self.row([service], earliest=[earliest])
        return self.add(retain, [service], earliest=[earliest])

    def replay(self, model, x):
        """Only price data may vary across active widths of the same FULL graph."""
        if len(x) != 7:
            return None
        dispatch = dispatch_key(x)
        if dispatch not in model.replay_dispatches or x[4:] in model.route_coordinates.get(dispatch, ()):
            return None
        key = (dispatch, x[4])
        if key not in self.surfaces:
            prices = bind_replay(model, x)
            if prices is not None and prices.topology != self.topology:
                raise ValueError("Replay prices belong to a different operator order.")
            self.surfaces[key] = prices
        return self.surfaces[key]


def _neighbors(context, scale, points):
    from .pricing import distance

    return sorted((distance(context + scale, dims), j) for j, dims in enumerate(points))


def _weights(order):
    if order[0][0] == 0:
        if len(order) > 1 and order[1][0] == 0:
            return None
        return ((order[0][1], 1.0),)
    if len(order) > 4 and order[3][0] == order[4][0]:
        # Ties at the cutoff depend on the operator price. Use its exact lookup.
        return None
    terms = [(j, 1 / d**2) for d, j in order[:4]]
    total = sum(w for _, w in terms)
    return tuple((j, w / total) for j, w in terms)


@dataclass(frozen=True)
class ReplayPrices:
    """A price vector with variable attention columns and no scheduling edges."""

    topology: str
    fixed: tuple
    dynamic: tuple
    surfaces: tuple

    @cached_property
    def native(self):
        from srl._engine_cpp import _ReplayPrices

        columns = [(i, [term[1:] for term in terms]) for i, terms in self.dynamic]
        return _ReplayPrices(self.fixed, columns, self.surfaces)

    def weights(self, context, native):
        if native:
            nearest = self.native.nearest(context, 5)
        else:
            nearest = (_neighbors(context, scale, points) for scale, points in self.surfaces)
        return [_weights(order) for order in nearest]

    def lookup(self, quote, context, weights):
        result = list(self.fixed)
        for slot, terms in self.dynamic:
            service = earliest = 0.0
            for pid, index, samples, factor, first, last in terms:
                stencil = weights[index]
                if stencil is None:
                    value = quote(pid, context + self.surfaces[index][0])
                else:
                    value = sum(samples[j] * weight for j, weight in stencil)
                duration = value * factor
                service += duration
                earliest = max(last, max(earliest, first) + duration)
            result[slot] = (service, earliest)
        return result


def bind_replay(model, x):
    """Keep every private launch price and release inside its owning attention column."""
    dispatch = dispatch_key(x)
    row, values = model._priced_nodes(x)
    offsets = model._submission_offsets(x, row, "repeated")
    replay = model.body.get("replay", {}).get(dispatch, {}).get(row.key)
    adjusted = model.replay_keys(row.key) if replay else set()
    experts = model.bank.get("experts", {}).get("prices", {})
    plan = row.binding.plan
    prices = list(plan.price_pairs(row.cells, values, offsets))
    dynamic, surfaces = [], {}
    for slot, group in enumerate(plan.groups):
        if plan.order.resources[slot][0][2] != "attention":
            continue
        terms = []
        for i in group:
            if len(row.cells[i]) != 1:
                return None
            ((pid, grid),) = row.cells[i]
            if pid in experts or model.labels[pid][2] != "attention":
                return None
            first = last = 0.0
            if offsets is not None:
                for rank, a, b in plan.releases[i]:
                    first = max(first, offsets[rank][a])
                    last = max(last, offsets[rank][b])
            scale = tuple(grid)
            factor = replay["factor"] if (pid, scale) in adjusted else 1.0
            entries = model.samples(pid, price_dispatch(x))
            surface = (scale, tuple(dims for dims, _ in entries))
            index = surfaces.setdefault(surface, len(surfaces))
            samples = tuple(value for _, value in entries)
            if factor != 1.0:
                checked_price(max(samples) * factor, pid)
            terms.append((pid, index, samples, factor, first, last))
        prices[slot] = (0.0, 0.0)
        dynamic.append((slot, tuple(terms)))
    return ReplayPrices(plan.identity, tuple(prices), tuple(dynamic), tuple(surfaces))
