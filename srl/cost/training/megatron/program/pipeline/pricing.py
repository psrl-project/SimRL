"""Price each pipeline rendezvous once using simultaneous observations on its two endpoints."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict

import numpy as np

from ..pricing import request
from .capture import tensor, validate_payload
from .plan import Exchange, Pipeline


def contract(plan: Pipeline, batch) -> dict:
    """Bind each physical peer pair to a transport implementation and activation dtype."""
    result = {}
    for op in plan.exchanges:
        row = batch[op.left]["links"][op.name]
        link = f"{op.left}/{op.right}"
        for side in ("forward", "backward"):
            if row[side] is None:
                continue
            desc = dict(dtype=row[side]["dtype"], implementation=row["implementation"])
            if result.setdefault(link, desc) != desc:
                raise ValueError("A pipeline link changed its backend or tensor type during calibration.")
    return result


def observe(plan: Pipeline, batch, step: int) -> list[dict]:
    """Exclude arrival skew. Keep the rank-local envelopes separate from the shared service time."""
    records = []
    for op in plan.exchanges:
        a, b = (batch[r]["links"][op.name] for r in op.members)
        records.append(
            dict(
                step=step,
                forward=op.forward,
                backward=op.backward,
                members=list(op.members),
                tensors=[a["forward"], a["backward"]],
                seconds=[a["local_s"], b["local_s"], min(a["seconds"], b["seconds"])],
            )
        )
    return records


def _key(members, tensors, first):
    """Distinguish the initial receive envelope from subsequent unidirectional sends."""
    payloads = tuple((tuple(t["shape"]), t["bytes"], t["dtype"]) if t else None for t in tensors)
    return tuple(members), payloads, first


def _sequence(tensors):
    sizes = {t["shape"][0] for t in tensors if t}
    return sizes.pop() if len(sizes) == 1 else None


class PipelinePrices:
    """Bind payloads to simultaneous endpoint measurements, independent of target clocks."""

    def __init__(self, data: dict, ranks: list[dict], trials: int):
        self.ranks = ranks
        self.trials = trials
        self.links = data["links"]
        groups = defaultdict(dict)
        self.intervals = defaultdict(dict)
        edges = {
            (r, d["mesh"]["pp"][d["mesh"]["stage"] + 1]) for r, d in enumerate(ranks) if not d["mesh"]["post_process"]
        }
        if set(self.links) != {f"{a}/{b}" for a, b in edges}:
            raise ValueError("Missing or unbound physical pipeline link.")
        for link in self.links.values():
            implementation = link["implementation"]
            if (
                not implementation.get("backend")
                or type(implementation.get("variable")) is not bool
                or link.get("dtype") not in {"torch.float16", "torch.bfloat16", "torch.float32"}
            ):
                raise ValueError("Invalid pipeline transport or tensor type.")
        for row in data["samples"]:
            members, tensors = row["members"], row["tensors"]
            first = row["forward"] == 0
            values = row["seconds"]
            if tuple(members) not in edges or len(tensors) != 2 or not any(tensors):
                raise ValueError("P2P price refers to an invalid physical link.")
            if (
                type(row["step"]) is not int
                or row["step"] < 0
                or any(i is not None and (type(i) is not int or i < 0) for i in (row["forward"], row["backward"]))
            ):
                raise ValueError("Invalid pipeline trial or microbatch ID.")
            if len(values) != 3 or not np.isfinite(values).all() or min(values) < 0 or values[2] == 0:
                raise ValueError("Invalid P2P price or endpoint envelope.")
            rank, peer = members
            link = self.links[f"{rank}/{peer}"]
            for payload, side in zip(tensors, ("forward", "backward"), strict=True):
                if (payload is None) != (row[side] is None):
                    raise ValueError("Transport directions do not match the microbatch IDs.")
                if payload:
                    validate_payload(payload, ranks[rank], link["dtype"])
            key = _key(members, tensors, first)
            position = (row["forward"], row["backward"])
            column = groups[key].setdefault(position, {})
            if row["step"] in column:
                raise ValueError("Duplicate P2P price in a joint trial.")
            column[row["step"]] = values
            # A duplex transaction with unequal lengths has two independent price axes.
            # Only use a 1-D bracket when both shapes grow along the same known axis.
            if (length := _sequence(tensors)) and link["implementation"]["variable"]:
                self.intervals[self._line(members, tensors, first)][length] = key

        self.groups = {}
        for key, positions in groups.items():
            columns = {}
            for position, by_step in positions.items():
                steps = sorted(by_step)
                panel = np.array([by_step[i if i in by_step else steps[i % len(steps)]] for i in range(self.trials)])
                panel.setflags(write=False)
                columns[position] = panel
            self.groups[key] = columns, columns[max(columns)]

    @staticmethod
    def _line(members, tensors, first):
        return (*members, first, *(tuple(t["shape"][1:]) if t else None for t in tensors))

    def describe(self, op: Exchange, layout, *, payloads=None) -> dict:
        link = self.links[f"{op.left}/{op.right}"]

        def wire(index):
            if index is None:
                return None
            a, b = (layout.ranks[r]["microbatches"][index] for r in op.members)
            key = op.members, a["token_rows"], len(a["lengths"]), b["token_rows"], len(b["lengths"])
            if payloads is not None and key in payloads:
                return payloads[key]
            source = tensor(a, self.ranks[op.left], link["dtype"])
            if source != tensor(b, self.ranks[op.right], link["dtype"]):
                raise ValueError("The two stages disagree on the pipeline tensor.")
            if payloads is not None:
                payloads[key] = source
            return source

        return dict(
            members=list(op.members),
            tensors=[wire(op.forward), wire(op.backward)],
            devices=[self.ranks[r]["mesh"]["pipeline_device"] for r in op.members],
            first_receive=op.forward == 0,
            **link,
        )

    @staticmethod
    def gap(identity, op, spec):
        return request(identity, "pipeline", block=op.family, **spec)

    def _column(self, key, op):
        # All positions in a group share the same directions. Expand a longer
        # schedule from the last matching position, independent of file order.
        positions, last = self.groups[key]
        return positions.get((op.forward, op.backward), last)

    def _lookup(self, op, spec):
        members, tensors, first = spec["members"], spec["tensors"], spec["first_receive"]
        key = _key(members, tensors, first)
        if key in self.groups:
            return self._column(key, op), "exact"
        length = _sequence(tensors)
        anchors = self.intervals.get(self._line(members, tensors, first))
        if length and anchors:
            sizes = sorted(anchors)
            j = bisect_left(sizes, length)
            if 0 < j < len(sizes):
                a, b = sizes[j - 1 : j + 1]
                fraction = (length - a) / (b - a)
                return (self._column(anchors[a], op), self._column(anchors[b], op), fraction), "interpolated"
        return None, "absent"

    def quote(self, identity, plan, layout):
        gaps = {}
        columns = []
        methods = Counter()
        payloads = {}
        for op in plan.exchanges:
            spec = self.describe(op, layout, payloads=payloads)
            column, method = self._lookup(op, spec)
            methods[method] += 1
            if column is None:
                gap = self.gap(identity, op, spec)
                gaps[gap["id"]] = gap
            else:
                columns.append(column)
        return columns, gaps, dict(methods)


class StageProfile:
    """Scale independent stage intervals without importing the early participant's barrier wait."""

    def __init__(self, fragment, template, rules, stages, durations, schedule):
        self.durations = durations
        timings = {t.name: t for t in schedule.timings}
        cursor = [0.0] * len(stages)
        boundary = [[] for _ in stages]
        groups = defaultdict(list)
        spans = defaultdict(list)
        self.joins = []
        self.calls = [[] for _ in stages]
        for index, (node, slot) in enumerate(zip(fragment.graph.nodes, fragment.slots, strict=True)):
            if not slot or len({stages[r] for r, _ in slot.sources}) == 1:
                continue
            # A blocking cross-stage reduction separates two local timing windows. Its
            # service time comes from the later arrival, not the end-to-end rank window.
            arrivals = dict(slot.arrivals)
            locations = []
            for r, i in slot.sources:
                call = template[r][i]["collective"]
                locations.append((r, len(boundary[r])))
                self.calls[r].append(dict(call, shape=rules[f"{r}/{i}"]))
                span = timings[arrivals[r]].finish_s - cursor[r]
                spans[stages[r], len(boundary[r])].append((r, span))
                cursor[r] = timings[node.name].finish_s
                boundary[r].append(i)
            self.joins.append((index, locations))
        for r, last in enumerate(fragment.ends):
            spans[stages[r], len(boundary[r])].append((r, timings[last].finish_s - cursor[r]))
        for i, slot in enumerate(fragment.slots):
            if not slot or len({stages[r] for r, _ in slot.sources}) > 1:
                continue
            r, position = slot.sources[0]
            segment = sum(c < position for c in boundary[r])
            groups[stages[r], segment].append(i)
        self.segments = []
        for key, rows in spans.items():
            scale = max(span for _, span in rows)
            if scale <= 0 or not groups[key]:
                raise ValueError("A pipeline timing segment has no local observations.")
            self.segments.append((groups[key], key[1], [r for r, _ in rows], scale))

    def price(self, windows):
        """Preserve simultaneous rank prices and scale only the corresponding stage or shared service."""
        values = self.durations.copy()
        local = []
        for calls, window in zip(self.calls, windows, strict=True):
            pieces = window["pieces"]
            for spec, actual in zip(calls, pieces, strict=True):
                if spec["asynchronous"] or any(
                    spec[k] != actual[k] for k in ("op", "members", "src", "dtype", "reduce_op", "shape")
                ):
                    raise ValueError("The cross-stage timing and native collective inventories differ.")
            local.append([c["local_ms"] for c in pieces] + [window["local_ms"]])
        for indices, segment, members, scale in self.segments:
            values[indices] *= max(local[r][segment] for r in members) * 1e-3 / scale
        for i, locations in self.joins:
            values[i] = min(windows[r]["pieces"][j]["collective_ms"] for r, j in locations) * 1e-3
        if not np.isfinite(values).all() or min(values) < 0 or max(values) <= 0:
            raise ValueError("Invalid segmented pipeline calibration.")
        return values
