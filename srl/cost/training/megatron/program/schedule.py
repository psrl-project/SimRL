"""Schedule calls to local Megatron units and blocking point to point operations."""

from __future__ import annotations

from collections import Counter, defaultdict
from graphlib import TopologicalSorter

import numpy as np

from srl.cost.graph import Stream

from .pipeline import Exchange
from .ports import TransferCache
from .timeline import ScheduleMetrics


class ScheduleEvaluator(ScheduleMetrics):
    """Only port clocks and named unit references scale with the accumulation count."""

    def __init__(self, entries, units, plan=None):
        self.entries = entries
        self.plan = plan
        self.calls = tuple(units[b.unit].ports for b in entries)
        ranks = len(self.calls[0].exits)
        exchanges = plan.exchanges if plan else ()
        positions = plan.positions if plan else {b: i for i, b in enumerate(entries)}
        families = Counter()
        self.exits = []
        self.ends = []
        self.input_clocks = []
        cursor = 1  # Clock zero is ready at the beginning of every trial.
        for ports in self.calls:
            families.update(ports.families)
            self.exits.append(tuple(range(cursor, cursor + len(ports.outputs))))
            self.ends.append([cursor + i for i in ports.exits])
            self.input_clocks.append([None] * ranks)
            cursor += len(ports.outputs)

        self.boundaries = {}
        self.links = []
        self.services = {}
        link_clock = {}
        for i, op in enumerate(exchanges):
            families["pp_boundary"] += 2
            families[op.family] += 1
            for side, rank in enumerate(op.members):
                self.boundaries[op, rank] = cursor + side
            for side in range(3):
                self.services[cursor + side] = len(entries) + i, side
            link_clock[op] = cursor + 2
            cursor += 3

        self.node_count = sum(families.values())
        self.families = dict(families)
        self.clock_count = cursor
        # A path has a source clock, an invocation, an output and an input.
        # A wire uses the same representation with a single fixed incoming price.
        paths = defaultdict(list)
        arrivals = {}
        for rank in range(ranks):
            tails = {}
            compute = Stream("compute", rank)
            previous = 0
            for action in plan.sequence(rank) if plan else entries:
                if isinstance(action, Exchange):
                    boundary = self.boundaries[action, rank]
                    link = link_clock[action]
                    after = rank == action.right and action.forward == 0
                    arrivals[action, rank] = previous if after else boundary
                    parent = link if after else previous
                    sources = {parent, tails.get(compute, 0)}
                    for source in sources:
                        paths[boundary].append((source, *self.services[boundary], None))
                    tails[compute] = boundary
                    previous = boundary if after else link
                    continue
                j = positions[action]
                if self.input_clocks[j][rank] is not None:
                    raise ValueError("Repeated rank invocation in the scheduled training step.")
                self.input_clocks[j][rank] = previous
                ports = self.calls[j]
                for stream, root, port in ports.inputs.get(rank, ()):
                    sources = {tails.get(stream, 0)}
                    if root:
                        sources.add(previous)
                    for output in ports.routes[port]:
                        target = self.exits[j][output]
                        for source in sources:
                            paths[target].append((source, j, output, port))
                    tails[stream] = self.exits[j][ports.tails[stream]]
                previous = self.ends[j][rank]

        wires = {}
        for op in exchanges:
            link = link_clock[op]
            parents = [arrivals[op, r] for r in op.members]
            self.links.append((op, link, parents))
            for source in dict.fromkeys((*parents, wires.get(op.members, 0))):
                paths[link].append((source, *self.services[link], None))
            wires[op.members] = link

        if any(None in row for row in self.input_clocks) or set(paths) != set(range(1, cursor)):
            raise ValueError("Not every unit port or transfer was scheduled.")
        dependencies = {i: {edge[0] for edge in incoming} for i, incoming in paths.items()}
        self.order = tuple((i, tuple(paths[i])) for i in TopologicalSorter(dependencies).static_order() if i)

    def clocks(self, panels, transfers: TransferCache | None = None):
        """Evaluate max plus paths, preserving the same trial index at every rendezvous."""
        if len(panels) != len(self.calls) + len(self.links):
            raise ValueError("Missing or duplicate price panel in the training schedule.")
        trials = len(panels[0])
        if not trials or any(len(p) != trials for p in panels):
            raise ValueError("Every unit requires the same simultaneous trial count.")
        if self.links:
            wire = np.asarray(panels[len(self.calls) :])
            if wire.shape != (len(self.links), trials, 3) or not np.isfinite(wire).all() or np.any(wire < 0):
                raise ValueError("Each pipeline exchange needs two boundary prices and a wire service price.")
        matrices = (transfers or TransferCache()).resolve(self.calls, panels[: len(self.calls)])
        times = np.zeros((self.clock_count, trials))
        for i, incoming in self.order:
            result = times[i]
            for source, j, output, port in incoming:
                shift = panels[j][:, output] if port is None else matrices[j][output, port]
                np.maximum(result, times[source] + shift, out=result)
        return times

    def run(self, panels, transfers, weights):
        times = self.clocks(panels, transfers)

        def duration(i):
            panel, slot = self.services[i]
            return panels[panel][:, slot]

        return self.summarize(times, duration, weights)[0]
