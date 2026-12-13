"""Resolve measured operator columns over collator geometry, keeping trials and peers aligned."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from math import fsum

import numpy as np

from srl.cost.graph.evidence import digest

from .blocks import Block
from .lower import Fragment


def request(identity, kind, **details):
    """Return a content addressed probe request shared by every affected workload."""
    spec = dict(identity=identity, kind=kind, **details)
    return dict(id=digest(spec), **spec)


def _coordinate(rows):
    return fsum(x[0] for x in rows) / max(1, len(rows))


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
        groups = defaultdict(list)
        self.widths = set()
        self.evidence = []
        for sample in spec["samples"]:
            geometry = sample["geometry"]
            if bool(geometry) != block.variable or (geometry and len(geometry) != len(fragment.ends)):
                raise ValueError("A pricing observation has an incompatible physical geometry.")
            if len(sample["seconds"]) != len(names):
                raise ValueError("Price columns were truncated. Use null to declare a missing operation.")
            for coord in geometry:
                self.widths.add(coord[1])
                self.evidence.append(coord)
            groups[_coordinate(geometry)].append(sample)
        self.anchors = sorted(groups)
        if not groups:
            raise ValueError(f"No price evidence for {block.key}.")
        rows = np.asarray([s["geometry"] for s in spec["samples"]], dtype=float)
        self.floor, self.ceiling = rows.min(axis=0), rows.max(axis=0)
        self.data = {}
        self.geometry = {}
        for x, samples in groups.items():
            values = np.array([obs["seconds"] for obs in samples], dtype=np.float64)
            if np.any(values < 0) or np.isinf(values).any():
                raise ValueError("Invalid native operator durations.")
            self.data[x] = values[np.arange(trials) % len(samples)]
            self.geometry[x] = np.asarray([obs["geometry"] for obs in samples], dtype=float).mean(axis=0)
        self.attention = np.array([n.family.startswith(("attention", "core_attn")) for n in self.nodes])
        self.owner = np.array([n.stream.index for n in self.nodes])
        self.groups = {}
        for i, slot in enumerate(fragment.slots):
            if slot and len(slot.sources) > 1:
                self.groups.setdefault(tuple(r for r, _ in slot.sources), []).append(i)

    def covers(self, geometry):
        """A mean can hide out-of-range work on the slowest rank. Check every physical extent too."""
        x = _coordinate(geometry)
        if not self.anchors[0] <= x <= self.anchors[-1]:
            return False
        if not geometry:
            return self.floor.size == 0
        rows = np.asarray(geometry)
        return bool(
            rows.shape == self.floor.shape
            and all(g[1] in self.widths for g in geometry)
            and np.all(rows >= self.floor)
            and np.all(rows <= self.ceiling)
        )

    def quote(self, geometry):
        """Interpolate only between compatible anchors. Never substitute an unrelated nearest layout."""
        x = _coordinate(geometry)
        hi = bisect_left(self.anchors, x)
        if not self.covers(geometry):
            return None, [request(self.identity, "calibration", block=self.key, geometry=geometry)], "absent"
        upper = self.anchors[hi]
        lower = upper if x == upper else self.anchors[hi - 1]
        missing = []
        for p in dict.fromkeys((lower, upper)):
            for index in np.flatnonzero(np.isnan(self.data[p]).any(axis=0)):
                node = self.nodes[index]
                missing.append(
                    request(
                        self.identity,
                        "collective" if index in self._join_indices() else "operator",
                        block=self.key,
                        anchor=p,
                        name=node.name,
                        family=node.family,
                    )
                )
        if missing:
            return None, missing, "missing"
        if lower == upper:
            exact = np.array_equal(self.geometry[lower], np.asarray(geometry))
            return self.data[lower], [], "exact_anchor" if exact else "matched_mean_rows"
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
        a, b = self.data[lower], self.data[upper]
        target_prices = a * (1 - t) + b * t
        # Select one complete peer group at a time. The local scale preserves each node's
        # expectation for attention work, asymmetric packing and subgroup payloads.
        mean = a * (1 - alpha) + b * alpha
        scale = np.divide(target_prices, mean, out=np.ones_like(mean), where=mean != 0)
        return (a * scale, b * scale, alpha), [], "joint_interpolation"

    def _join_indices(self):
        return {i for indices in self.groups.values() for i in indices}


def joint_scenarios(panels, prior=None):
    """Integrate a shared anchor quantile without a Cartesian product across microbatches.

    At each quantile, one observation supplies every rank of a block. Each block sees
    its own two neighbors with their exact probabilities. A repeated role never
    averages away a slow participant before the communication edges are evaluated.
    """
    boundaries = sorted({0.0, 1.0, *(p[2] for p in panels if isinstance(p, tuple))})
    prior = None if prior is None else np.asarray(prior, dtype=float)
    if len(boundaries) == 2:
        return np.concatenate(panels, axis=1), prior
    matrices, probabilities = [], []
    for left, right in zip(boundaries, boundaries[1:]):
        columns = [p[int(left < p[2])] if isinstance(p, tuple) else p for p in panels]
        trials = len(columns[0])
        matrices.append(np.concatenate(columns, axis=1))
        probabilities.extend([(right - left) / trials] * trials if prior is None else (right - left) * prior)
    return np.concatenate(matrices, axis=0), np.asarray(probabilities)
