"""Contract constant parts of a repeated replay without changing the physical graph."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from .replica_steps import dispatch_key


def _join(outputs, indices, release=0.0):
    """Max-plus expression over the zero clock and preceding variable completions."""
    paths = {0: release}
    for index in indices:
        for source, shift in outputs[index].items():
            if shift > paths.get(source, -1.0):
                paths[source] = shift
    return paths


def _arrival(paths, clock):
    value = 0.0
    for source, delta in paths:
        candidate = clock[source] + delta
        if candidate > value:
            value = candidate
    return value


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
class ReplaySchedule:
    """Only attention prices can depend on changing context within a fixed decode shape."""

    instructions: tuple
    exits: tuple
    surfaces: tuple

    @cached_property
    def _cpp_plan(self):
        from srl._engine_cpp import _ReplayPlan

        instructions = [
            (paths, index, prices, factor, submitted)
            for paths, _, index, prices, factor, submitted in self.instructions
        ]
        return _ReplayPlan(instructions, self.exits, self.surfaces)

    def evaluate(self, quote, x, *, cpp_replay=False):
        context = (x[2], x[4], x[5], x[6])
        if cpp_replay:
            orders = self._cpp_plan.nearest(context, 5)
        else:
            orders = (_neighbors(context, scale, points) for scale, points in self.surfaces)
        stencils = [_weights(order) for order in orders]
        if cpp_replay and None not in stencils:
            return self._cpp_plan.evaluate(stencils)
        clock = [0.0]
        for paths, pid, index, prices, factor, submitted in self.instructions:
            weights = stencils[index]
            if weights is None:
                value = quote(pid, context + self.surfaces[index][0])
            else:
                value = sum(prices[j] * weight for j, weight in weights)
            duration = value * factor
            clock.append(max(submitted, _arrival(paths, clock) + duration))
        return [_arrival(paths, clock) / 1000 for paths in self.exits]


def _compile(model, x):
    dispatch = dispatch_key(x)
    graph, values = model._priced_nodes(x)
    key = model.graph_keys[id(graph)]
    offsets = model._submission_offsets(x, graph, "repeated")
    replay = model.body.get("replay", {}).get(dispatch, {}).get(key)
    adjusted = model.replay_keys(key) if replay else set()
    dynamic = []
    surfaces = {}
    outputs = []
    plan = model.schedule_template(graph)
    times = plan.times(graph, values, offsets)
    for parents, group, price in zip(plan.order.parents, plan.groups, times, strict=True):
        cells = graph["nodes"][group[-1]][1]
        submitted = release = 0.0
        if offsets is not None:
            for rank, first, last in plan.releases[group[-1]]:
                release = max(release, offsets[rank][first])
                submitted = max(submitted, offsets[rank][last])
        ready = _join(outputs, parents)
        variable = any(model.labels[pid][2] == "attention" for pid, _ in cells)
        if variable:
            if len(cells) != 1 or len(group) != 1:
                return None
            ready[0] = max(ready[0], release)
            pid, grid = cells[0]
            if pid in model.bank.get("experts", {}).get("prices", {}):
                return None
            scale = tuple(grid)
            factor = replay["factor"] if (pid, scale) in adjusted else 1.0
            entries = model.body["prices"][pid]
            surface = (scale, tuple(tuple(dims) for dims, _ in entries))
            index = surfaces.setdefault(surface, len(surfaces))
            prices = tuple(value for _, value in entries)
            dynamic.append((tuple(ready.items()), pid, index, prices, factor, submitted))
            outputs.append({len(dynamic): 0.0})
        else:
            end = {source: shift + price.service for source, shift in ready.items()}
            end[0] = max(end[0], price.earliest)
            outputs.append(end)
    exits = tuple(tuple(_join(outputs, indices).items()) for indices in plan.order.exits)
    return ReplaySchedule(tuple(dynamic), exits, tuple(surfaces))


class RepeatedReplay:
    """Cache only unambiguous, single-replica FULL decode with invariant non-attention coordinates."""

    def __init__(self, model):
        self.model = model
        self.schedules = {}
        self.variable_routes = {
            dispatch: {tuple(coord) for coord, _, _ in rows}
            for dispatch, rows in model.bank.get("experts", {}).get("scenarios", {}).items()
        }
        self.supported = {
            d
            for d, rows in model.bank["variants"].items()
            if d.startswith("FULL/decode/") and len({key for _, key in rows}) == 1
        }

    def estimate(self, x, *, cpp_replay=False):
        dispatch = dispatch_key(x)
        if len(x) != 7 or dispatch not in self.supported or x[4:] in self.variable_routes.get(dispatch, ()):
            return None
        key = x[:5]
        if key not in self.schedules:
            self.schedules[key] = _compile(self.model, x)
        schedule = self.schedules[key]
        return None if schedule is None else schedule.evaluate(self.model.quote, x, cpp_replay=cpp_replay)
