"""Evaluate the shared execution graph for an aligned ensemble of simultaneous prices."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from srl.cost.graph import StreamScheduler

from .lower import assemble, assemble_pipeline


class ScheduleMetrics:
    """Report rank windows in the same units for compact and expanded evaluation."""

    def _pipeline(self, times, duration, phases, total, weights):
        """Separate link service, peer waiting, and the enclosing F/B intervals on each rank."""
        wait = np.zeros_like(phases["forward"])
        service = np.zeros_like(wait)
        for op, pos, parents in self.links:
            start = times[pos] - duration(pos)
            for r, parent in zip(op.members, parents, strict=True):
                wait[r] += np.maximum(start - times[parent], 0.0)
                service[r] += duration(pos)
        batch = phases["forward"] + phases["backward"]
        phases["sync"] += wait + service
        for op, _, _ in self.links:
            for r in op.members:
                phases["sync"][r] += duration(self.boundaries[op, r])
        end = times[self.ends[-1]]
        if not np.allclose(sum(phases.values()), end, atol=1e-10, rtol=1e-10):
            raise ValueError("Pipeline windows do not conserve rank time.")

        def avg(v):
            return np.average(v, axis=1, weights=weights).tolist()

        # The pipeline drains as the first stage finishes its final backward pass. Later
        # stages can already be finalizing gradients. Never add this diagnostic to the step.
        last = times[self.input_clocks[-3]]
        drain = last.max(axis=0) - last
        window = last.max(axis=0) - times[self.ends[0]].min(axis=0)
        idle = (wait + drain).mean(axis=0)
        bubble = np.divide(idle, window, out=np.zeros_like(idle), where=window > 0)
        return dict(
            stages=self.plan.stages,
            busy_s=avg(batch),
            wait_s=avg(wait),
            service_s=avg(service),
            drain_s=avg(drain),
            finish_skew_s=avg(total - end),
            per_rank_s={p: avg(v) for p, v in phases.items()},
            bubble_fraction=float(np.average(bubble, weights=weights)),
        )

    def summarize(self, times, duration, weights):
        previous = np.zeros_like(times[self.ends[0]])
        phases = defaultdict(lambda: np.zeros_like(previous))
        for j, (block, group) in enumerate(zip(self.entries, self.ends, strict=True)):
            current = times[group]
            if self.plan and j:
                previous = times[self.input_clocks[j]]
            phases[block.phase] += current - previous
            previous = current
        total = previous.max(axis=0)
        if not np.allclose(total, times.max(axis=0), atol=1e-10, rtol=1e-10):
            raise ValueError("A graph node escaped the training step boundaries.")
        if weights is not None and (
            weights.shape != total.shape or np.any(weights <= 0) or not np.isclose(weights.sum(), 1)
        ):
            raise ValueError("Invalid joint scenario probabilities.")
        pipeline = self._pipeline(times, duration, phases, total, weights) if self.plan else None
        result = dict(
            total_s=float(np.average(total, weights=weights)),
            rank_s=np.average(previous, axis=1, weights=weights).tolist(),
            phase_max_rank_s={p: float(np.average(v.max(axis=0), weights=weights)) for p, v in phases.items()},
            trials=len(total),
            nodes=self.node_count,
            families=self.families.copy(),
        )
        if self.plan:
            result["pipeline"] = pipeline
        return result, total


class Timeline(ScheduleMetrics):
    """Cache the dependency order once per schedule. Apply max before averaging across observations."""

    def __init__(self, entries, units, plan=None):
        self.entries = entries
        self.plan = plan
        if plan:
            self.graph, ends, input_clocks, self.permutation = assemble_pipeline(entries, units, plan)
            self.canonical = np.argsort(self.permutation)
        else:
            self.graph, ends = assemble(entries, units)
        index = {n.name: i for i, n in enumerate(self.graph.nodes)}
        self.order = [(index[n.name], tuple(index[k] for k in n.depends_on)) for n in self.graph.topological_order()]
        self.ends = [[index[k] for k in row] for row in ends]
        if plan:
            self.input_clocks = [[index.get(k, -1) for k in row] for row in input_clocks]
            self.boundaries = {(op, r): index[f"{op.name}/r{r}"] for op in plan.exchanges for r in op.members}
            self.links = [
                (op, index[op.name], [index[k] for k in self.graph.nodes[index[op.name]].depends_on[:2]])
                for op in plan.exchanges
            ]
        self.node_count = len(self.graph.nodes)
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
            if self.plan:
                group = (
                    "pipeline"
                    if node.stream.kind.startswith("pipeline/")
                    else str(self.plan.stages[node.stream.index])
                )
                result.setdefault("stage", defaultdict(float))[group] += float(value)
            result["phase"][node.phase.value] += float(value)
            result["family"][node.family] += float(value)
            result["stream"][node.stream.kind] += float(value)
        return {k: dict(v) for k, v in result.items()}

    def clocks(self, costs):
        """Return every finish clock for diagnostics and schedule parity checks."""
        if not np.isfinite(costs).all() or np.any(costs < 0) or costs.shape[1] != len(self.order):
            raise ValueError("The prepared graph has an invalid price vector.")
        times = costs.T.copy()
        for i, parents in self.order:
            if len(parents) == 1:
                times[i] += times[parents[0]]
            elif parents:
                times[i] += np.maximum.reduce([times[j] for j in parents])
        return times

    def run(self, costs, *, weights=None, explain=False, attribute=False):
        """Evaluate every recorded trial and optionally audit it against the reference scheduler."""
        times = self.clocks(costs)
        result, total = self.summarize(times, lambda i: costs[:, i], weights)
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
