"""Bind a new active width inside one observed, fixed-size native decode replay."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from math import isfinite

from ..coverage import MissingGraph, MissingPrice, NeedCalibration, projection_requests, request
from ..replica_steps import price_dispatch
from . import Rebinding
from .physical import axes


def single_token(layout):
    """Exclude speculative, replicated, partial-logit and mixed steps."""
    rank = layout.ranks[0]
    return (
        not layout.representatives
        and rank.mode == "FULL"
        and rank.phase == "decode"
        and len(rank.rows) == rank.logit_rows == rank.tokens
    )


def support(program, layout, width):
    """Keep implementation, launch cadence and prices together in one measurement panel."""
    rank = layout.ranks[0]
    groups = defaultdict(dict)
    for key, other in program.descriptors.items():
        row = other.ranks[0]
        if row.padded != rank.padded or not single_token(other):
            continue
        for index in program.index[key]:
            model = program.panels[index]
            variants = {k for _, k in model.bank["variants"][other.dispatch]}
            if not model.bank.get("experts") and len(variants) == 1:
                groups[index][row.tokens] = key
    # Two interior observations verify the interval against its endpoints.
    indices = [k for k, rows in groups.items() if len(rows) >= 4 and min(rows) < rank.tokens < max(rows)]
    if not indices:
        raise NeedCalibration(
            "No measured replay interval for " + layout.dispatch,
            [request("price", reason="unbracketed active decode width")],
        )
    index = program.choose(indices, width)
    rows = groups[index]
    widths = sorted(rows)
    # Validate the adjacent bracket with one more neighbor on each side where available.
    start = min(max(0, bisect_left(widths, rank.tokens) - 2), len(widths) - 4)
    return tuple(program.observed(index, rows[n]) for n in widths[start : start + 4])


def _lerp(x, a, b, u, v):
    return u + (v - u) * (x - a) / (b - a)


def _grid(grids, widths, target, kind):
    """The replay stays fixed. Only a proven row-linear runner launch can resize."""
    if all(g == grids[0] for g in grids):
        return grids[0]
    if kind not in ("logits", "comm-logits"):
        raise ValueError("The padded replay volume changed.")
    result = []
    for column in zip(*grids, strict=True):
        if len(set(column)) == 1:
            result.append(column[0])
        elif all(v * widths[0] == column[0] * w for v, w in zip(column, widths, strict=True)):
            value, remainder = divmod(column[0] * target, widths[0])
            if remainder:
                raise ValueError("Fractional launch grid at the active width.")
            result.append(value)
        else:
            raise ValueError("Unresolved output launch grid.")
    return result


def _output_projection(program, anchors, widths, target, label, prices):
    """Match one independently issued output GEMM at every support width, including any memset."""
    rank, _, kind, owner = label[:4]
    if owner != "runner/aten::mm" or kind != "logits" or label[5] is not None:
        raise ValueError("Kernel implementation changed inside the replay interval.")
    probes = program.projections
    records = []
    for a in anchors:
        launches = []
        for i, (_, cells) in enumerate(a.graph["nodes"]):
            for pid, grid in cells:
                desc = a.model.labels[pid]
                if (desc[0], desc[3]) != (rank, owner):
                    continue
                first, last = a.graph["release_slots"][i][0]
                if (
                    len(cells) != 1
                    or len(grid) != 1
                    or len(desc[4]) != 1
                    or first < 0
                    or first != last
                    or a.graph["launch_kinds"][rank][first] == 1
                ):
                    raise ValueError("The output projection is not independently issued.")
                launches.append((pid, [desc[4][0], grid[0]]))
        kinds = [sig[0][0] for _, sig in launches]
        if kinds not in (["kernel"], ["gpu_memset", "kernel"]):
            raise ValueError("Ambiguous output projection launches.")
        records.append(launches)
    observed = [[entry for _, entry in group] for group in records]
    candidates = [
        dims[1:]
        for r, dims in probes
        if r == rank
        and dims[0] == widths[0]
        and all(
            probes.get((rank, (w, *dims[1:])), {}).get("launches") == seq
            for w, seq in zip(widths, observed, strict=True)
        )
    ]
    if not candidates:
        dims = program.program.vocabulary_candidate(rank, anchors[0].size)
        if dims:
            keys = [(rank, (w, *dims)) for w in widths]
            if all(
                key not in probes or probes[key]["launches"] == seq for key, seq in zip(keys, observed, strict=True)
            ):
                missing = [key for key in [*keys, (rank, (target, *dims))] if key not in probes]
                if missing:
                    raise NeedCalibration("Verify the local output projection.", projection_requests(missing))
    if len(candidates) != 1:
        raise ValueError("Need one output projection matching all measured launches.")
    key = rank, (target, *candidates[0])
    if key not in probes:
        raise NeedCalibration("Missing output projection.", projection_requests([key]))
    sample = probes[key]
    launches = sample["launches"]
    matches = [i for i, seq in enumerate(observed) if launches[:-1] == seq[:-1] and launches[-1][0] == seq[-1][0]]
    if not matches:
        raise ValueError("Unobserved output projection launch sequence.")
    matched = records[matches[0]]
    pid, volume = matched[-1][0], launches[-1][1]
    desc = anchors[0].model.labels[pid]
    if desc[:4] != label[:4] or desc[5:] != label[5:]:
        raise ValueError("Output projection ownership changed.")
    # The probe times the entire call. Its preceding memset has already been priced.
    if any(k not in prices for k, _ in matched[:-1]):
        raise ValueError("Unverified output projection setup.")
    duration = sample["us"] - sum(prices[k][0][1] for k, _ in matched[:-1])
    if duration <= 0 or type(volume) is not int or volume <= 0:
        raise ValueError("Output projection probe is shorter than its setup.")
    return pid, desc, [volume], duration


def rebind(program, layout, anchors):
    """Retain the KV price surface instead of baking the first context into the replay."""
    base = anchors[0]
    model = base.model
    shape = base.graph.binding.key
    launches = base.graph.get("launch_kinds", ())
    if not base.graph.get("release_slots") or not launches or not all(1 in kinds for kinds in launches):
        raise MissingPrice("Missing native replay launch positions.")
    if any(a.graph.binding.plan.order is not base.graph.binding.plan.order for a in anchors[1:]):
        raise MissingGraph("Decode replay dependencies changed.", [request("dependency")])
    if any(a.graph.binding.key != shape for a in anchors[1:]):
        raise NeedCalibration("Incompatible replay price coordinates.", [request("price")])
    widths = [a.layout.ranks[0].tokens for a in anchors]
    target = layout.ranks[0].tokens
    upper = bisect_left(widths, target)
    lo, hi = upper - 1, upper
    held_out = {i: {} for i in (1, len(widths) - 2)}
    nodes, labels, prices, missing = [], {}, {}, []
    isolated = 0
    for rows in zip(*(a.graph.cells for a in anchors), strict=True):
        cells = []
        for column in zip(*rows, strict=True):
            pid = column[0][0]
            label = model.labels[pid]
            rank, _, kind, owner = label[:4]
            try:
                if any(p != pid for p, _ in column):
                    for p, _ in column:
                        other = model.labels[p]
                        if other[:4] != label[:4] or other[5:] != label[5:] or other[4][0][0] != "kernel":
                            raise ValueError("The owner, lane or launch kind changed.")
                    pid, label, grid, us = _output_projection(program, anchors, widths, target, label, prices)
                    isolated += 1
                    labels[pid] = label
                    cells.append([pid, grid])
                    prices[pid] = [[list(axes(kind, layout.features, rank)) + grid, us]]
                    continue
                grid = _grid([g for _, g in column], widths, target, kind)
            except NeedCalibration as exc:
                missing.extend(exc.tasks)
                continue
            except ValueError as exc:
                missing.append(request("implementation", rank=rank, owner=owner, slot=label[6], reason=str(exc)))
                continue
            if pid in labels:
                raise ValueError("A physical packet has multiple owners.")
            labels[pid] = label
            cells.append([pid, grid])
            values = [a.values[p, tuple(g)] for a, (p, g) in zip(anchors, column, strict=True)]
            for i, table in held_out.items():
                table[pid, tuple(column[i][1])] = _lerp(widths[i], widths[0], widths[-1], values[0], values[-1])
            if kind == "attention":
                # Only the adjacent widths supply context samples. The outer widths validate the interval.
                samples, factors = [], []
                for a in (anchors[lo], anchors[hi]):
                    rows = model.samples(pid, price_dispatch(a.layout.features))
                    points = [
                        (dims, us) for dims, us in rows if dims[0] == a.layout.features[4] and dims[3:] == tuple(grid)
                    ]
                    if not points:
                        raise MissingPrice("Incomplete attention price surface for " + pid)
                    samples.extend(points)
                    key = a.graph.key
                    replay = model.body.get("replay", {}).get(a.layout.dispatch, {}).get(key)
                    factors.append(
                        replay["factor"] if replay and (pid, tuple(grid)) in model.replay_keys(key) else 1.0
                    )
                factor = _lerp(target, widths[lo], widths[hi], *factors)
                dispatch = price_dispatch(layout.features)
                prices[pid] = [[[*dispatch, *dims], us * factor] for dims, us in samples]
            else:
                value = _lerp(target, widths[lo], widths[hi], values[lo], values[hi])
                prices[pid] = [[list(axes(kind, layout.features, rank)) + grid, value]]
            if any(not isfinite(us) or us < 0 for _, us in prices[pid]):
                raise ValueError("Invalid decode replay prices.")
        nodes.append(cells)
    if missing:
        raise NeedCalibration("Unresolved packet in " + layout.dispatch, missing)
    counts = dict(padded_replay=len(prices) - isolated, output_projection=isolated)
    choices = sorted(range(len(anchors)), key=lambda i: abs(anchors[i].layout.features[3] - layout.features[3]))
    return Rebinding(
        base.graph.reprice(nodes, layout.dispatch),
        labels,
        prices,
        tuple(choices),
        dict(prices=counts, mapped_projection_packets=isolated),
        held_out,
    )
