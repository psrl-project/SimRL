"""Rebind verified prefill and mixed regions or estimate from sparse support on request."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from functools import lru_cache

from srl.cost.graph.evidence import digest

from ..coverage import MissingGraph, MissingPrice, NeedCalibration, request
from . import Rebinding
from .parametric import differing_regions, grid_rule, periodic_volume, tiled_volume
from .physical import axes
from .projections import expert_axis, match_launches, owner_slots, resolve_projections, router_projection


def _blend(left, right, weight):
    if isinstance(left, list):
        return [_blend(a, b, weight) for a, b in zip(left, right, strict=True)]
    return (1 - weight) * left + weight * right


def _queries(layout):
    return tuple((c < p, q) for c, p, q in layout.ranks[0].rows)


def _geometry_key(label):
    return digest([*label[:6], label[6][0], *label[7:]])


@lru_cache(maxsize=8)
def _grids(model):
    lines = defaultdict(set)
    identities = {}
    for dispatch, variants in model.bank["variants"].items():
        if "@" in dispatch:
            continue
        mode, phase, padded, _ = dispatch.split("/")
        for key in {key for _, key in variants}:
            for _, cells in model.rows[key]["nodes"]:
                for pid, volumes in cells:
                    if len(volumes) == 1:
                        if pid not in identities:
                            identities[pid] = _geometry_key(model.labels[pid])
                        lines[identities[pid], phase].add((int(padded), volumes[0]))
    return lines


def _volume(anchors, layout, label, column):
    points = tuple((a.size, v) for a, v in zip(anchors, column, strict=True))
    target = layout.ranks[0]
    triton = len(label[4]) == 1 and label[4][0][1].startswith("triton_")
    extended = set(points)
    if triton:
        key = (_geometry_key(label), target.phase)
        extended.update(*(_grids(m)[key] for m in {a.model for a in anchors}))
    try:
        rule = grid_rule(points)
    except ValueError:
        rule = None
    if rule and all(rule(t) == v for t, v in extended):
        return rule(target.padded)
    if triton:
        return periodic_volume(tuple(sorted(extended)), target.padded, (points[2][0], points[3][0]))
    samples = tuple((_queries(a.layout), v) for a, v in zip(anchors, column, strict=True))
    return tiled_volume(samples, _queries(layout), expert_axis(anchors[0], label))


def _bundle_changed(anchors, frames, name, launches):
    """Reprice all legs together when an independently measured projection changes."""
    for a, frame in zip(anchors, frames, strict=True):
        row = frame.slots[name]
        if len(row) != len(launches):
            return True
        for (i, j), (signature, _) in zip(row, launches, strict=True):
            pid, _ = a.graph["nodes"][i][1][j]
            if a.model.labels[pid][4] != [signature]:
                return True
    return False


def _slot(anchors, layout, frames, selected, name, pos, projection, weight, held_out, router):
    row = frames[selected].slots[name]
    index = row.index(pos)
    label_id, _ = anchors[selected].graph["nodes"][pos[0]][1][pos[1]]
    label = anchors[selected].model.labels[label_id]
    if projection is not None:
        signature, volume = projection["launches"][index]
        if label[2] != "compute" or label[5] is not None or signature[0] != label[4][0][0]:
            raise ValueError("projection conflicts with physical owner")
        label = [*label[:4], [signature], *label[5:]]
        if any(len(frame.slots[name]) != len(row) for frame in frames) or (
            len(row) > 1 and _bundle_changed(anchors, frames, name, projection["launches"])
        ):
            reference = anchors[selected]
            legs = [reference.graph["nodes"][i][1][j] for i, j in row]
            times = [reference.values[pid, tuple(vol)] for pid, vol in legs]
            if sum(times) <= 0:
                raise ValueError("no price for multipacket projection")
            return label, [volume], projection["us"] * times[index] / sum(times), "projection"
    elif any(len(frame.slots[name]) != 1 for frame in frames):
        raise ValueError("unexpected multi-issue packet")
    cells = []
    for a, frame in zip(anchors, frames, strict=True):
        i, j = frame.slots[name][index]
        cells.append(a.graph["nodes"][i][1][j])
    records = [a.model.labels[pid] for a, (pid, _) in zip(anchors, cells, strict=True)]
    bases = [record[:4] + record[5:6] + record[7:] for record in records]
    if any(b != bases[0] for b in bases):
        raise ValueError("owner, fusion, channel or lane changed")
    if projection is not None:
        scale = [volume]
        if any(record[4] != [signature] for record in records[1:5]):
            return label, scale, projection["us"], "projection"
    else:
        if any(record[4] != label[4] for record in records):
            return router(name, label)
        columns = zip(*(coords for _, coords in cells), strict=True)
        scale = [_volume(anchors, layout, label, column) for column in columns]
    if label[5] is not None:
        # Arrival skew changes ranks between observations. Remove it at the
        # rendezvous, before interpolating one joint service time across sizes.
        times = [
            min(a.values[k, tuple(v)] for k, v in a.graph["nodes"][frame.slots[name][index][0]][1])
            for a, frame in zip(anchors, frames, strict=True)
        ]
    else:
        times = [a.values[p, tuple(v)] for a, (p, v) in zip(anchors, cells, strict=True)]
    for side in (2, 3):
        query = (anchors[side].size - anchors[1].size) / (anchors[4].size - anchors[1].size)
        observed = cells[side]
        held_out[side][observed[0], tuple(observed[1])] = _blend(times[1], times[4], query)
    return label, scale, _blend(times[2], times[3], weight), "interpolated"


def rebind(program, layout, anchors, *, redistributed=False):
    size = layout.ranks[0].padded
    weight = (size - anchors[2].size) / (anchors[3].size - anchors[2].size)
    graphs = [a.graph for a in anchors]
    details = {}
    if redistributed:
        if any(a.model.bank.get("experts") for a in anchors) or any(
            graph.binding.key != graphs[0].binding.key for graph in graphs[1:]
        ):
            raise ValueError("Redistributed prompts require matching nonrouted schedules.")
        details.update(
            approximate=True,
            attention_pairs=layout.features[5],
            support_pairs=[a.layout.features[5] for a in anchors],
            recommendation=request("implementation", reason="verify the changed distribution of prompt lengths"),
        )
    projections = resolve_projections(program, layout, anchors)
    try:
        frames, assignments, widths = program.interval(anchors)
        choices = [
            i
            for i, counts in enumerate(widths)
            if all(k in projections and len(projections[k]["launches"]) == count for k, count in counts.items())
        ]
        if not choices:
            raise ValueError("A projection needs an unobserved launch count.")
        selected = min(choices, key=lambda i: abs(anchors[i].size - size))
    except ValueError as exc:
        changed = differing_regions(graphs, [a.model.labels for a in anchors])
        tasks = [request("implementation", rank=r, owner=k) for r, k in changed]
        if tasks:
            raise NeedCalibration("Unverified operator implementation for " + layout.dispatch, tasks) from exc
        raise MissingGraph("Unverified dependencies for " + layout.dispatch, [request("dependency")]) from exc
    assigned = assignments[int(selected >= 3)]
    template = anchors[selected]
    counts = Counter()
    nodes = []
    labels = {}
    prices = {}
    unresolved = {}
    held_out = {2: {}, 3: {}}
    positions = {}

    def router(name, label):
        return router_projection(program, anchors, layout, frames, positions, name, label)

    for i, packets in enumerate(template.graph.cells):
        issued = []
        for j, (original, _) in enumerate(packets):
            name = frames[selected].nodes[i][j]
            projection = projections.get(assigned.get((i, j)))
            try:
                label, scale, us, method = _slot(
                    anchors, layout, frames, selected, name, (i, j), projection, weight, held_out, router
                )
                pid = digest(label)[:24]
            except NeedCalibration as exc:
                unresolved.update((digest(task), task) for task in exc.tasks)
                continue
            except ValueError as exc:
                rank, _, kind, owner, _, _, slot, *_ = template.model.labels[original]
                task = request("implementation", rank=rank, owner=owner, slot=slot, family=kind, reason=str(exc))
                unresolved[digest(task)] = task
                continue
            if not math.isfinite(us) or us < 0 or pid in labels:
                raise ValueError("Invalid or duplicated region price.")
            counts[method] += 1
            labels[pid] = label
            prices[pid] = [[list(axes(label[2], layout.features, label[0])) + scale, us]]
            issued.append([pid, scale])
        nodes.append(issued)
    if unresolved:
        raise NeedCalibration("unresolved physical regions for " + layout.dispatch, list(unresolved.values()))
    graph = template.graph.reprice(nodes, layout.dispatch)
    return Rebinding(
        graph,
        labels,
        prices,
        tuple(choices),
        dict(prices=dict(counts), mapped_projection_packets=len(assigned), **details),
        held_out,
    )


def _observed_price(anchor, pid, grid):
    """A second interpolation inside a sparse anchor would hide missing measurements."""
    rank, _, kind = anchor.model.labels[pid][:3]
    coord = axes(kind, anchor.layout.features, rank) + tuple(grid)
    if not any(tuple(x) == coord for x, _ in anchor.model.body["prices"].get(pid, ())):
        raise MissingPrice(
            f"Missing sparse anchor price for {pid}.",
            tasks=[request("operator", rank=rank, family=kind, identity=pid, coordinates=coord)],
        )
    value = anchor.values[pid, tuple(grid)]
    if not math.isfinite(value) or value < 0:
        raise ValueError("Invalid sparse prefill observation.")
    return value


def approximate(program, layout, anchors):
    """Reuse one entire observed plan, preserving barriers, fused packets and submission edges."""
    near, other = anchors
    if any(a.model.bank.get("experts") for a in anchors) or near.graph.binding.key != other.graph.binding.key:
        raise ValueError("A sparse prefill needs matching nonrouted dependencies across ranks.")
    size = layout.ranks[0].padded
    ratio = size / near.size
    nodes, labels, prices = [], {}, {}
    for packets, peers in zip(near.graph.cells, other.graph.cells, strict=True):
        cells = []
        for (pid, grid), (peer, alternate) in zip(packets, peers, strict=True):
            label = near.model.labels[pid]
            if pid != peer or label != other.model.labels[peer] or pid in labels:
                raise ValueError("Sparse prefill anchors disagree on implementation or launch ownership.")
            if any((v - w) * (near.size - other.size) < 0 for v, w in zip(grid, alternate, strict=True)):
                raise ValueError("Nonmonotone launch volume across prefill anchors.")
            # Keep fixed grids intact. Varying grids are estimates, not verified tile rules.
            scale = [
                v if v == w else (v * size + near.size - 1) // near.size for v, w in zip(grid, alternate, strict=True)
            ]
            duration = _observed_price(near, pid, grid)
            _observed_price(other, peer, alternate)
            if grid != alternate and label[2] not in ("logits", "comm-logits"):
                duration *= ratio
            cells.append([pid, scale])
            labels[pid] = label
            prices[pid] = [[list(axes(label[2], layout.features, label[0])) + scale, duration]]
        nodes.append(cells)
    graph = near.graph.reprice(nodes, layout.dispatch)
    _check_probes(program, layout, graph, labels)
    evidence = dict(
        approximate=True,
        template=near.layout.dispatch,
        row_ratio=ratio,
        prices=dict(approximate=len(prices)),
        recommendation=request("implementation", reason="verify sparse prefill implementation and prices"),
    )
    return Rebinding(graph, labels, prices, (0, 1), evidence)


def _check_probes(program, layout, graph, labels):
    if program.projections:
        slots = owner_slots(graph, labels)
        for (rank, owner, _), shape in program.program.projections(layout).items():
            measured = program.projections.get((rank, shape))
            if measured and not match_launches(slots[rank, owner], measured["launches"]):
                raise NeedCalibration(
                    "An isolated projection contradicts the sparse prefill implementation.",
                    [request("implementation", rank=rank, owner=owner, shape=shape)],
                )


def interpolate_width(program, layout, anchors):
    """Interpolate complete operator service while retaining one observed launch sequence."""
    left, right = anchors
    near = min(anchors, key=lambda a: abs(a.size - layout.ranks[0].padded))
    plan = near.graph.binding.plan
    services = []
    for a in anchors:
        for entries in a.graph.cells:
            for pid, grid in entries:
                _observed_price(a, pid, grid)
        services.append(tuple(plan.times(a.graph.cells, a.values, None)))
    labels, prices = {}, {}
    for group, first, last in zip(plan.groups, *services, strict=True):
        family = near.model.labels[near.graph.cells[group[-1]][0][0]][2]
        axis = {"attention": 5, "logits": 3, "comm-logits": 3}.get(family, 4)
        x, lo, hi = (item.features[axis] for item in (layout, left.layout, right.layout))
        weight = (x - lo) / (hi - lo) if hi != lo else 0.5
        service = _blend(first.service, last.service, weight)
        original = first.service if near is left else last.service
        if not original and service:
            raise MissingPrice("Cannot distribute service across an empty operator.")
        # Preserve packet shares so internal late submissions and explicit DAG inspection agree.
        factor = service / original if original else 1.0
        for i in group:
            for pid, grid in near.graph.cells[i]:
                label = near.model.labels[pid]
                coord = list(axes(label[2], layout.features, label[0])) + list(grid)
                if pid in labels:
                    raise MissingPrice("Width interpolation needs distinct physical price slots.")
                labels[pid] = label
                prices[pid] = [[coord, near.values[pid, tuple(grid)] * factor]]
    row = near.graph.reprice(near.graph.cells, layout.dispatch)
    _check_probes(program, layout, row, labels)
    evidence = dict(
        approximate=True,
        template=near.layout.dispatch,
        prices=dict(operator_interpolation=len(plan.groups)),
        recommendation=request("price", reason="verify interpolated operator service at this prefill width"),
    )
    return Rebinding(row, labels, prices, (0, 1), evidence)
