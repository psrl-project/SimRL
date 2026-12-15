"""Reify the joint price scenarios as ordinary SimRL execution graphs on demand."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from srl.cost.graph import CompletionEvent, ExecutionGraph, GraphEvaluator, StepEstimate, TimingWindow

from .interfaces import materialize
from .layout import StepLayout
from .record import shapes_for
from .schedule import ExecutionSchedule
from .timeline import Timeline

if TYPE_CHECKING:
    from .runtime import TrainingProgram


@dataclass(frozen=True)
class BoundTrainingStep:
    """One prospective physical step. Missing prices preclude all schedule queries."""

    program: TrainingProgram
    layout: StepLayout
    coverage: dict
    requests: tuple[dict, ...]
    calls: ExecutionSchedule | None
    panels: tuple[np.ndarray, ...] | None
    routing: dict
    weights: np.ndarray | None = None

    @cached_property
    def timeline(self) -> Timeline | None:
        """Materialize the reference DAG only for inspection or critical path attribution."""
        return None if self.requests else self.program._timeline(self.layout.count)

    @cached_property
    def costs(self) -> np.ndarray | None:
        if self.requests:
            return None
        costs = np.concatenate(self.panels, axis=1)
        return costs[:, self.timeline.permutation] if self.timeline.plan else costs

    def estimate(self, *, explain=False) -> dict:
        """Evaluate each simultaneous trial first, then average its critical path."""
        if self.requests:
            return dict(complete=False, total_s=None, coverage=self.coverage, unpriced=list(self.requests))
        if explain:
            result = self.timeline.run(self.costs, weights=self.weights, explain=True)
        else:
            result = self.calls.run(self.panels, self.program.transfers, self.weights)
        return dict(complete=True, coverage=self.coverage, unpriced=[], **result)

    def reprice(self, factors: dict[str, float]) -> dict:
        """Run a fixed-topology what-if experiment, rescheduling all joint rank scenarios."""
        if self.requests:
            raise ValueError("Cannot perform a sensitivity analysis with missing prices.")
        if not factors or set(factors) - self.timeline.families.keys():
            raise ValueError("Provide at least one operator family present in this graph.")
        if any(not np.isfinite(v) or v < 0 for v in factors.values()):
            raise ValueError("A duration multiplier must be finite and nonnegative.")
        scale = np.array([factors.get(n.family, 1.0) for n in self.timeline.graph.nodes])
        updated = self.timeline.run(self.costs * scale, weights=self.weights, attribute=True)
        return dict(updated, factors=factors, baseline_s=self.estimate()["total_s"])

    def graph(self, trial: int) -> ExecutionGraph:
        """Return a priced graph for a single trial, preserving real dependencies and stream identities."""
        if self.requests:
            raise ValueError(f"Cannot materialize an unpriced graph ({len(self.requests)} gaps).")
        if type(trial) is not int or not 0 <= trial < len(self.costs):
            raise ValueError("Requested trial is outside the calibration.")
        return ExecutionGraph(
            tuple(
                replace(n, query=None, duration_s=float(t))
                for n, t in zip(self.timeline.graph.nodes, self.costs[trial], strict=True)
            )
        )

    def scenario(self, trial: int, *, instance_id="training", step_id=0) -> StepEstimate:
        """Run the reference evaluator for one joint scenario, including the optimizer and final rendezvous."""
        graph = self.graph(trial)
        result = GraphEvaluator(float).evaluate(graph)
        ends = {t.name: t.finish_s for t in result.timings}
        events = []
        window = TimingWindow.HOST_SYNC
        for block, indices in zip(self.timeline.blocks, self.timeline.ends, strict=True):
            if block.phase == "sync":
                continue
            label = f"{block.phase}/{block.index}" if block.index >= 0 else block.phase
            events.append(CompletionEvent(label, max(ends[graph.nodes[i].name] for i in indices), window))
        if self.timeline.plan:
            events.sort(key=lambda ev: ev.at_s)
        events.append(CompletionEvent("training_done", result.total_s, window))
        return StepEstimate(
            instance_id=instance_id,
            step_id=step_id,
            device_s=result.total_s,
            window=window,
            per_rank={k.index: v for k, v in result.streams.items() if k.kind == "compute"},
            events=tuple(events),
            attribution=result.attribution,
            unpriced=result.unpriced,
            schedule=result,
        )

    def _tensor(self, block, r, i, call, shape):
        """Bind native shapes and directed peer volumes. Predictions of token counts are expectations."""
        item = dict(call, shape=list(shape), rank=r)
        if call.get("flow"):
            peers = call["members"]
            matrix = self.routing[block.index][1][peers[0], call["layer"]]
            if call["flow"] == "return":
                matrix = matrix.T
            local = peers.index(r)
            item["expected_send"] = matrix[local].tolist()
            item["expected_recv"] = matrix[:, local].tolist()
            item["shape"][0] = float(matrix[local].sum())
        return item

    def _exchanges(self):
        """Export one directed forecast per expert process group, layer and microbatch."""
        result = []
        rows = {}
        for micro, (_, exchanges, method) in self.routing.items():
            for (root, layer), matrix in exchanges.items():
                members = self.program.ranks[root]["mesh"]["ep"]
                received = matrix.sum(axis=0)
                for rank, count in zip(members, received, strict=True):
                    rows[micro, rank, layer] = float(count)
                result.append(
                    dict(
                        microbatch=micro,
                        layer=layer,
                        members=members,
                        method=method,
                        expected_dispatch=matrix.tolist(),
                        expected_return=matrix.T.tolist(),
                        expected_expert_rows=received.tolist(),
                    )
                )
        return result, rows

    def inspect(self, trial=0) -> dict:
        """Export graph edges, the launch inventory, a priced timeline and its actual critical path."""
        estimate = self.scenario(trial)
        average = self.timeline.run(self.costs, weights=self.weights, attribute=True)
        graph = self.timeline.graph
        times = {t.name: t for t in estimate.schedule.timings}
        critical = set(estimate.schedule.critical_path)
        nodes = []
        cursor = 0
        exchanges, expected_rows = self._exchanges()
        for ordinal, block in enumerate(self.timeline.blocks):
            key = block.key
            spec = self.program.blocks[key]
            geometry = block.geometry(self.layout)
            shape = shapes_for(spec["axes"], geometry)
            tensors = materialize(spec, geometry)
            for slot in self.program.fragments[key].slots:
                pos = self.timeline.canonical[cursor] if self.timeline.plan else cursor
                n = graph.nodes[pos]
                cursor += 1
                t = times[n.name]
                row = dict(
                    name=n.name,
                    rank=n.stream.index,
                    stream=n.stream.kind,
                    family=n.family,
                    phase=n.phase.value,
                    block=key,
                    microbatch=block.index,
                    parents=n.depends_on,
                    start_s=t.start_s,
                    end_s=t.finish_s,
                    duration_s=t.duration_s,
                    slack_s=t.slack_s,
                    critical=n.name in critical,
                    origins=n.origins,
                    marker=slot is None,
                )
                if slot is not None:
                    r, i = slot.sources[0]
                    tag = spec["lines"][r][i]
                    row["layer"] = tag["layer"]
                    if n.family in {"experts", "experts_grad"}:
                        row["expected_expert_rows"] = expected_rows[block.index, r, row["layer"]]
                    if slot.arrivals:
                        participants = []
                        for peer, parent in slot.arrivals:
                            ref = f"{ordinal}/{block.key}/{parent}"
                            ready = times[ref].finish_s
                            participants.append(
                                dict(rank=peer, source=ref, arrival_s=ready, blocked_s=t.start_s - ready)
                            )
                        row["arrivals"] = participants
                    for direction in ("input", "output", "gradient"):
                        ref = f"{r}/{i}/{direction}"
                        if ref in tensors:
                            row[direction] = tensors[ref]
                    if "collective" in tag:
                        row["collective"] = self._tensor(block, r, i, tag["collective"], shape[f"{r}/{i}"])
                        row["members"] = tag["collective"]["members"]
                        row["layer"] = row["collective"].get("layer", row["layer"])
                    if slot.offload:
                        row["shard"] = slot.offload
                nodes.append(row)
        if self.timeline.plan:
            self._pipeline_nodes(nodes, times, critical)
        batches = []
        for k in range(self.layout.count):
            batches.append(
                [
                    dict(
                        rank=r,
                        replica=self.program.replicas[r],
                        logical_tokens=sum(m["lengths"]),
                        attention_lengths=m["attention_lengths"],
                        token_rows=m["token_rows"],
                        attention_pairs=sum(s * s for s in m["attention_lengths"]),
                    )
                    for r, m in enumerate(self.layout.column(k))
                ]
            )
        return dict(
            identity=self.program.identity,
            coverage=self.coverage,
            microbatches=batches,
            expert_exchanges=exchanges,
            trial=trial,
            trial_s=estimate.device_s,
            total_s=average["total_s"],
            critical_s=average["critical_s"],
            probability=float(self.weights[trial]) if self.weights is not None else 1 / len(self.costs),
            compiler_graphs={
                key: graph for r in self.program.ranks for key, graph in r.get("compiler_graphs", {}).items()
            },
            timing_window=estimate.window.value,
            events={ev.kind: ev.at_s for ev in estimate.events},
            nodes=nodes,
        )

    def _pipeline_nodes(self, nodes, times, critical):
        """Expose both arrivals and both message IDs, even for one duplex transaction."""
        for row in nodes:
            desc = self.program.ranks[row["rank"]]
            row["stage"] = desc["mesh"]["stage"]
            if row.get("layer", -1) >= 0:
                row["global_layer"] = desc["layers"][row["layer"]]["global_index"]
        graph = self.timeline.graph
        for op, index, parents in self.timeline.links:
            positions = [self.timeline.boundaries[op, r] for r in op.members] + [index]
            for pos in positions:
                node = graph.nodes[pos]
                t = times[node.name]
                row = dict(
                    name=node.name,
                    rank=node.stream.index,
                    stream=node.stream.kind,
                    stage=self.timeline.plan.stages[node.stream.index],
                    family=node.family,
                    phase=node.phase.value,
                    block="pipeline",
                    forward=op.forward,
                    backward=op.backward,
                    parents=node.depends_on,
                    start_s=t.start_s,
                    end_s=t.finish_s,
                    duration_s=t.duration_s,
                    slack_s=t.slack_s,
                    critical=node.name in critical,
                    origins=node.origins,
                    marker=False,
                )
                if pos == index:
                    row.update(self.program.pipeline.describe(op, self.layout))
                    row["arrivals"] = []
                    for peer, source in zip(op.members, parents, strict=True):
                        name = graph.nodes[source].name
                        ready = times[name].finish_s
                        row["arrivals"].append(
                            dict(rank=peer, source=name, arrival_s=ready, blocked_s=t.start_s - ready)
                        )
                nodes.append(row)
        nodes.sort(key=lambda item: item["start_s"])
