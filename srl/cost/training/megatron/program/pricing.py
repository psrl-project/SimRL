"""Resolve measured operator columns over collator geometry, keeping trials and peers aligned."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from math import fsum

import numpy as np

from srl.cost.graph.cost_table import OperatorCostTable
from srl.cost.graph.evidence import digest

from .blocks import Block
from .lower import Fragment


def request(identity, kind, **details):
    """Return a content addressed probe request shared by every affected workload."""
    spec = dict(identity=identity, kind=kind, **details)
    return dict(id=digest(spec), **spec)


def _coordinate(rows):
    return fsum(x[0] for x in rows) / max(1, len(rows))


def _segments(geometry):
    return tuple(row[1] for row in geometry)


class PriceSurface:
    """Tabulate per-node seconds at observed anchors of the same physical implementation."""

    def __init__(self, identity: str, block: Block, fragment: Fragment, spec: dict, trials: int):
        self.identity = identity
        self.key = block.key
        self.nodes = fragment.graph.nodes
        names = [node.name for node in self.nodes]
        if spec["names"] != names:
            raise ValueError(f"Price ownership differs from the native trace for {self.key!r}.")
        self.trials = trials
        partitions = defaultdict(list)
        for sample in spec["samples"]:
            geometry = sample["geometry"]
            if bool(geometry) != block.variable or (geometry and len(geometry) != len(fragment.ends)):
                raise ValueError("A pricing observation has an incompatible physical geometry.")
            if len(sample["seconds"]) != len(names):
                raise ValueError("Price columns were truncated. Use null to declare a missing operation.")
            partitions[_segments(geometry)].append(sample)
        # Equal total rows can encode either one long sequence or several shorter ones.
        self.partitions = {}
        if len(partitions) > 1:
            self.partitions = {
                key: PriceSurface(identity, block, fragment, dict(spec, samples=rows), trials)
                for key, rows in partitions.items()
            }
            return
        if not partitions:
            raise ValueError(f"No price evidence for {block.key}.")
        self.segments = next(iter(partitions))
        groups = defaultdict(list)
        for sample in spec["samples"]:
            groups[_coordinate(sample["geometry"])].append(sample)
        self.anchors = sorted(groups)
        rows = np.asarray([s["geometry"] for s in spec["samples"]], dtype=float)
        self.floor, self.ceiling = rows.min(axis=0), rows.max(axis=0)
        self.table = OperatorCostTable(names, trials, unit="s")
        self.geometry = {}
        for x, samples in groups.items():
            values = np.array([obs["seconds"] for obs in samples], dtype=np.float64)
            if np.any(values < 0) or np.isinf(values).any():
                raise ValueError("Invalid native operator durations.")
            common = values[np.arange(trials) % len(samples)]
            # In a pipeline the same middle role can precede different P2P transactions.
            # Match the original joint trial and position before falling back to role reuse.
            if any("micro" in sample for sample in samples):
                grouped = defaultdict(dict)
                for i, sample in enumerate(samples):
                    micro, step = sample.get("micro"), sample["step"]
                    if type(micro) is not int or micro < -1 or type(step) is not int or step < 0:
                        raise ValueError("Invalid trial or microbatch in a joint price column.")
                    if step in grouped[micro]:
                        raise ValueError("Duplicate microbatch price in a joint trial.")
                    grouped[micro][step] = i
                for micro, observed in grouped.items():
                    rows_at_index = [observed[t] for t in sorted(observed)]
                    pick = [observed.get(t, rows_at_index[t % len(rows_at_index)]) for t in range(trials)]
                    self.table.add((x, micro), values[pick])
                # A longer schedule repeats the last available position of this role.
                # Cycling through flattened (step, micro) rows would scramble the joint trial.
                common = self.table[x, max(grouped)].durations.copy()
            # A supplemental sample can fall beyond the resampled joint trial count.
            common[:, np.isnan(values).any(axis=0)] = np.nan
            self.table.add(x, common)
            self.geometry[x] = np.asarray([obs["geometry"] for obs in samples], dtype=float).mean(axis=0)
        self.attention = np.array([n.family.startswith(("attention", "core_attn")) for n in self.nodes])
        self.owner = np.array([n.stream.index for n in self.nodes])
        self.groups = {}
        for i, slot in enumerate(fragment.slots):
            if slot and len(slot.sources) > 1:
                self.groups.setdefault(tuple(r for r, _ in slot.sources), []).append(i)

    def matching(self, geometry):
        """Select one observed vector of segment counts across the physical ranks."""
        if self.partitions:
            return self.partitions.get(_segments(geometry))
        return self if _segments(geometry) == self.segments else None

    def covers(self, geometry):
        """A mean can hide out-of-range work on the slowest rank. Check every physical extent too."""
        panel = self.matching(geometry)
        if panel is not self:
            return panel is not None and panel.covers(geometry)
        x = _coordinate(geometry)
        if not self.anchors[0] <= x <= self.anchors[-1]:
            return False
        if not geometry:
            return self.floor.size == 0
        rows = np.asarray(geometry)
        return bool(rows.shape == self.floor.shape and np.all(rows >= self.floor) and np.all(rows <= self.ceiling))

    def quote(self, geometry, *, micro=None):
        """Interpolate only between compatible anchors. Never substitute an unrelated nearest layout."""
        panel = self.matching(geometry)
        if panel is None or not panel.covers(geometry):
            return None, [request(self.identity, "calibration", block=self.key, geometry=geometry)], "absent"
        if panel is not self:
            return panel.quote(geometry, micro=micro)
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
                        segments=list(self.segments),
                        name=node.name,
                        family=node.family,
                    )
                )
        if missing:
            return None, missing, "missing"
        if lower == upper:
            exact = np.array_equal(self.geometry[lower], np.asarray(geometry))
            prices = self.table.lookup(lower, position=micro)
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
        a, b = (self.table.lookup(x, position=micro) for x in (lower, upper))
        target_prices = a * (1 - t) + b * t
        # Select one complete peer group at a time. The local scale preserves each node's
        # expectation for attention work, asymmetric packing and subgroup payloads.
        mean = a * (1 - alpha) + b * alpha
        scale = np.divide(target_prices, mean, out=np.ones_like(mean), where=mean != 0)
        return (a * scale, b * scale, alpha), [], "joint_interpolation"

    def extrapolate(self, geometry):
        """Extend a measured trend by at most a factor of two in length, preserving each joint trial."""
        panel = self.matching(geometry)
        if panel is None or not geometry or len(panel.anchors) < 2:
            return None
        if panel is not self:
            return panel.extrapolate(geometry)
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
    its own two neighbors with their exact probabilities. A repeated role never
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
