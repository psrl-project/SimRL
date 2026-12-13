"""Evaluate the shared execution graph for an aligned ensemble of simultaneous prices."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from srl.cost.graph import StreamScheduler

from .lower import assemble


class Timeline:
    """Cache the dependency order once per schedule. Apply max before averaging across observations."""

    def __init__(self, blocks, fragments):
        self.blocks = blocks
        self.graph, ends = assemble(blocks, fragments)
        index = {n.name: i for i, n in enumerate(self.graph.nodes)}
        self.order = [(index[n.name], tuple(index[k] for k in n.depends_on)) for n in self.graph.topological_order()]
        self.ends = [[index[k] for k in row] for row in ends]
        self.families = dict(Counter(n.family for n in self.graph.nodes))

    def _critical(self, times, costs, weights):
        """Attribute one longest path per joint scenario. Equal-length paths use dependency order."""
        active = np.zeros(times.shape, dtype=bool)
        last = np.asarray(self.ends[-1])
        active[last[np.argmax(times[last], axis=0)], np.arange(times.shape[1])] = True
        for i, parents in reversed(self.order):
            if len(parents) == 1:
                active[parents[0]] |= active[i]
            elif parents and active[i].any():
                columns = np.flatnonzero(active[i])
                candidates = np.asarray(parents)
                selected = np.argmax(times[np.ix_(candidates, columns)], axis=0)
                active[candidates[selected], columns] = True
        seconds = np.average(active * costs.T, axis=1, weights=weights)
        result = {k: defaultdict(float) for k in ("phase", "family", "stream")}
        for node, value in zip(self.graph.nodes, seconds, strict=True):
            result["phase"][node.phase.value] += float(value)
            result["family"][node.family] += float(value)
            result["stream"][node.stream.kind] += float(value)
        return {k: dict(v) for k, v in result.items()}

    def run(self, costs, *, weights=None, explain=False, attribute=False):
        """Evaluate every recorded trial and optionally audit it against the reference scheduler."""
        if not np.isfinite(costs).all() or np.any(costs < 0) or costs.shape[1] != len(self.order):
            raise ValueError("The prepared graph has an invalid price vector.")
        times = costs.T.copy()
        for i, parents in self.order:
            if len(parents) == 1:
                times[i] += times[parents[0]]
            elif parents:
                times[i] += np.maximum.reduce([times[j] for j in parents])
        previous = np.zeros_like(times[self.ends[0]])
        phases = defaultdict(lambda: np.zeros_like(previous))
        for block, group in zip(self.blocks, self.ends, strict=True):
            current = times[group]
            phases[block.phase] += current - previous
            previous = current
        total = previous.max(axis=0)
        if not np.allclose(total, times.max(axis=0), atol=1e-10, rtol=1e-10):
            raise ValueError("A graph node escaped the training step boundaries.")
        if weights is not None and (
            weights.shape != total.shape or np.any(weights <= 0) or not np.isclose(weights.sum(), 1)
        ):
            raise ValueError("Invalid joint scenario probabilities.")
        result = dict(
            total_s=float(np.average(total, weights=weights)),
            rank_s=np.average(previous, axis=1, weights=weights).tolist(),
            phase_max_rank_s={p: float(np.average(v.max(axis=0), weights=weights)) for p, v in phases.items()},
            trials=len(total),
            nodes=len(self.order),
            families=self.families,
        )
        if attribute or explain:
            result["critical_s"] = self._critical(times, costs, weights)
            if any(abs(sum(bucket.values()) - result["total_s"]) > 1e-9 for bucket in result["critical_s"].values()):
                raise ValueError("Critical-path attribution did not conserve the predicted time.")
        if explain:
            representative = int(np.argmin(abs(total - result["total_s"])))
            scheduler = StreamScheduler()
            durations = {node.name: float(v) for node, v in zip(self.graph.nodes, costs[representative], strict=True)}
            check = scheduler.schedule(self.graph, durations)
            if abs(check.total_s - total[representative]) > 1e-10:
                raise ValueError("Vector pricing differs from the stream scheduler.")
            result["example"] = dict(
                trial=representative,
                total_s=check.total_s,
                critical_path=list(check.critical_path),
                attribution=check.attribution,
            )
        return result
