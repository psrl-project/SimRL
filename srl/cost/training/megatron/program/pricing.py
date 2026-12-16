"""Resolve measured operator columns over collator geometry, keeping trials and peers aligned."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from math import fsum

import numpy as np

from srl.cost.graph.cost_table import OperatorCostTable
from srl.cost.graph.evidence import digest

from .blocks import ScheduleEntry
from .lower import ScheduleUnit


def request(identity, kind, **details):
    """Return a content addressed probe request shared by every affected workload."""
    spec = dict(identity=identity, kind=kind, **details)
    return dict(id=digest(spec), **spec)


def _coordinate(rows):
    return fsum(x[0] for x in rows) / max(1, len(rows))


def _segments(geometry):
    return tuple(row[1] for row in geometry)


def price_position(entry: ScheduleEntry, count: int, measured: int) -> int:
    """Choose a price coordinate without changing the scheduled unit.

    The first forward starts the step and the final backward precedes gradient
    finalization. For longer schedules repeat an interior observation when
    available, otherwise use the measured accumulation before finalization.
    """
    if entry.index < 0:
        return -1
    if entry.index == 0 and entry.unit in ("forward", "after_forward"):
        return 0
    if entry.index == count - 1:
        return measured - 1
    return min(entry.index, max(0, measured - 2))


class PriceSurface:
    """Tabulate per-node seconds at observed anchors of the same physical implementation."""

    def __init__(
        self, identity: str, block: ScheduleEntry, unit: ScheduleUnit, spec: dict, trials: int, *, pipeline=False
    ):
        self.identity = identity
        self.key = block.unit
        self.nodes = unit.graph.nodes
        names = [node.name for node in self.nodes]
        if spec["names"] != names:
            raise ValueError(f"Price ownership differs from the native trace for {self.key!r}.")
        partitions = defaultdict(list)
        for sample in spec["samples"]:
            geometry = sample["geometry"]
            if bool(geometry) != block.variable or (geometry and len(geometry) != len(unit.ends)):
                raise ValueError("A pricing observation has an incompatible physical geometry.")
            if len(sample["seconds"]) != len(names):
                raise ValueError("Price columns were truncated. Use null to declare a missing operation.")
            micro = sample.get("micro")
            if type(micro) is not int or micro < -1:
                raise ValueError("Invalid trial or microbatch in a joint price column.")
            partitions[_segments(geometry), micro].append(sample)
        self.missing_positions = frozenset(spec.get("missing_positions", ()))
        if not partitions and not self.missing_positions:
            raise ValueError(f"No price evidence for {block.unit}.")
        # Keep geometry bounds and interpolation anchors local to each measured
        # position. A packed row count alone does not identify the attention work.
        self.panels = {
            (segments, micro): _PricePanel(identity, self.key, unit, names, trials, samples, segments, micro, pipeline)
            for (segments, micro), samples in partitions.items()
        }

    def matching(self, geometry, *, micro: int):
        """Only price_position may map one schedule position to another."""
        return self.panels.get((_segments(geometry), micro))

    def covers(self, geometry, *, micro: int):
        panel = self.matching(geometry, micro=micro)
        return panel is not None and panel.covers(geometry)

    def quote(self, geometry, *, micro: int):
        panel = self.matching(geometry, micro=micro)
        if panel is None or not panel.covers(geometry):
            details = dict(block=self.key, geometry=geometry, micro=micro)
            if micro in self.missing_positions:
                details["reason"] = "no_common_length"
            gap = request(self.identity, "calibration", **details)
            return None, [gap], "absent"
        return panel.quote(geometry)

    def extrapolate(self, geometry, *, micro: int):
        panel = self.matching(geometry, micro=micro)
        return panel.extrapolate(geometry) if panel is not None else None


class _PricePanel:
    """A family of shape anchors with the same packing and position in the price table."""

    def __init__(self, identity, key, unit, names, trials, observations, segments, micro, pipeline):
        self.identity, self.key, self.nodes = identity, key, unit.graph.nodes
        self.segments, self.micro = segments, micro
        groups = defaultdict(list)
        for sample in observations:
            groups[_coordinate(sample["geometry"])].append(sample)
        self.anchors = sorted(groups)
        rows = np.asarray([s["geometry"] for s in observations], dtype=float)
        self.floor, self.ceiling = rows.min(axis=0), rows.max(axis=0)
        self.table = OperatorCostTable(names, trials, unit="s")
        self.geometry = {}
        for x, samples in groups.items():
            values = np.array([obs["seconds"] for obs in samples], dtype=np.float64)
            if np.any(values < 0) or np.isinf(values).any():
                raise ValueError("Invalid native operator durations.")
            observed = {}
            for i, sample in enumerate(samples):
                step = sample.get("step")
                if type(step) is not int or step < 0:
                    raise ValueError("Invalid trial or microbatch in a joint price column.")
                if step in observed:
                    raise ValueError("Duplicate microbatch price in a joint trial.")
                observed[step] = i
            # Pipeline transfers must use the same trial as the local clock.
            # Without P2P, cycle the complete rank rows uniformly at this anchor.
            indices = [observed[t] for t in sorted(observed)]
            pick = [indices[i % len(indices)] for i in range(trials)]
            if pipeline:
                pick = [observed.get(t, i) for t, i in enumerate(pick)]
            column = values[pick]
            column[:, np.isnan(values).any(axis=0)] = np.nan
            self.table.add(x, column)
            self.geometry[x] = np.asarray([obs["geometry"] for obs in samples], dtype=float).mean(axis=0)
        self.attention = np.array([n.family.startswith(("attention", "core_attn")) for n in self.nodes])
        self.owner = np.array([n.stream.index for n in self.nodes])
        self.groups = {}
        for i, slot in enumerate(unit.slots):
            if slot and len(slot.sources) > 1:
                self.groups.setdefault(tuple(r for r, _ in slot.sources), []).append(i)

    def covers(self, geometry):
        """Check every physical extent as well as the mean over ranks."""
        x = _coordinate(geometry)
        if not self.anchors[0] <= x <= self.anchors[-1]:
            return False
        if not geometry:
            return self.floor.size == 0
        rows = np.asarray(geometry)
        return bool(rows.shape == self.floor.shape and np.all(rows >= self.floor) and np.all(rows <= self.ceiling))

    def quote(self, geometry):
        x = _coordinate(geometry)
        hi = bisect_left(self.anchors, x)
        upper = self.anchors[hi]
        lower = upper if x == upper else self.anchors[hi - 1]
        missing = []
        for p in dict.fromkeys((lower, upper)):
            for index in self.table[p].missing:
                node = self.nodes[index]
                missing.append(
                    request(
                        self.identity,
                        "collective" if index in self._join_indices() else "operator",
                        block=self.key,
                        anchor=p,
                        micro=self.micro,
                        segments=list(self.segments),
                        name=node.name,
                        family=node.family,
                    )
                )
        if missing:
            return None, missing, "missing"
        if lower == upper:
            exact = np.array_equal(self.geometry[lower], np.asarray(geometry))
            prices = self.table.lookup(lower)
            return prices, [], "exact_anchor" if exact else "matched_mean_rows"
        left, right = self.geometry[lower], self.geometry[upper]
        target = np.asarray(geometry, dtype=float)
        alpha = (x - lower) / (upper - lower)
        t = np.full(len(self.nodes), alpha)
        for axis, owners in ((0, ~self.attention), (3, self.attention)):
            diff = right[:, axis] - left[:, axis]
            fraction = np.divide(target[:, axis] - left[:, axis], diff, out=np.full(len(diff), alpha), where=diff != 0)
            t[owners] = np.clip(fraction, 0, 1)[self.owner[owners]]
        for group, indices in self.groups.items():
            a = np.asarray(group)
            width = right[a, 0].sum() - left[a, 0].sum()
            share = (target[a, 0].sum() - left[a, 0].sum()) / width if width else alpha
            t[indices] = max(0.0, min(1.0, share))
        a, b = (self.table.lookup(x) for x in (lower, upper))
        target_prices = a * (1 - t) + b * t
        # Select one complete peer group at a time. The local scale preserves each node's
        # expectation for attention work, asymmetric packing and subgroup payloads.
        mean = a * (1 - alpha) + b * alpha
        scale = np.divide(target_prices, mean, out=np.ones_like(mean), where=mean != 0)
        return (a * scale, b * scale, alpha), [], "joint_interpolation"

    def extrapolate(self, geometry):
        """Extend a measured trend by at most a factor of two in length, preserving each joint trial."""
        if not geometry or len(self.anchors) < 2:
            return None
        target = np.asarray(geometry, dtype=float)
        limits = np.array([2, 1, 2, 4])
        if np.any(target * limits < self.floor) or np.any(target > self.ceiling * limits):
            return None
        near = min(self.anchors, key=lambda a: abs(a - _coordinate(geometry)))
        lo, hi = self.anchors[0], self.anchors[-1]
        if any(self.table[a].missing for a in (lo, hi, near)):
            return None

        def work(rows):
            values = np.where(self.attention, rows[self.owner, 3], rows[self.owner, 0])
            for group, indices in self.groups.items():
                values[indices] = rows[list(group), 0].sum()
            return values

        # Fixed launch overhead gives an elasticity near zero. Bound the response by linear
        # growth in token rows or attention work, and use the payload of all collective peers.
        start, end = (self.table.lookup(a).mean(axis=0) for a in (lo, hi))
        growth = work(self.geometry[hi]) / work(self.geometry[lo])
        usable = (start > 0) & (end > 0) & (growth > 1)
        elasticity = np.zeros(len(self.nodes))
        elasticity[usable] = np.clip(np.log(end[usable] / start[usable]) / np.log(growth[usable]), 0, 1)
        scale = (work(target) / work(self.geometry[near])) ** elasticity
        return self.table.lookup(near) * scale, dict(anchor=near, interval=[lo, hi])

    def _join_indices(self):
        return {i for indices in self.groups.values() for i in indices}


def joint_panels(panels, prior=None):
    """Integrate a shared anchor quantile without a Cartesian product across microbatches.

    At each quantile, one observation supplies every rank of a block. Each block sees
    its own two neighbors with their exact probabilities. A repeated unit never
    averages away a slow participant before the communication edges are evaluated.
    """
    boundaries = sorted({0.0, 1.0, *(p[2] for p in panels if isinstance(p, tuple))})
    prior = None if prior is None else np.asarray(prior, dtype=float)
    if len(boundaries) == 2:
        return tuple(panels), prior
    quantiles = tuple(zip(boundaries, boundaries[1:]))
    trials = len(panels[0][0] if isinstance(panels[0], tuple) else panels[0])
    widths = np.asarray([right - left for left, right in quantiles])
    if prior is None:
        weights = np.repeat(widths / trials, trials)
    else:
        weights = (widths[:, None] * prior).ravel()
    expanded = {}

    def column(panel):
        key = id(panel)
        if key not in expanded:
            if isinstance(panel, tuple):
                pieces = [panel[int(left < panel[2])] for left, _ in quantiles]
            else:
                pieces = [panel] * len(quantiles)
            expanded[key] = np.concatenate(pieces)
        return expanded[key]

    return tuple(map(column, panels)), weights


def joint_scenarios(panels, prior=None):
    """Materialize canonical node columns for an explicit execution graph."""
    columns, weights = joint_panels(panels, prior)
    return np.concatenate(columns, axis=1), weights
