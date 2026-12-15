"""Compile a fixed fragment into a longest path transfer between its visible ports."""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from hashlib import sha256

import numpy as np

from srl.cost.graph import ExecutionGraph, Phase
from srl.cost.graph.operators import OperatorGraph, OperatorKind


def _kind(node):
    if node.stream.kind.startswith("collective/"):
        return OperatorKind.COLLECTIVE
    if node.stream.kind == "host":
        return OperatorKind.HOST
    if node.stream.kind in ("d2h", "h2d") or node.family in ("optimizer_d2h", "optimizer_h2d"):
        return OperatorKind.TRANSFER
    family = node.family or ""
    if node.phase == Phase.SYNC or family.startswith(("wait_", "submit_")) or family == "weights_ready":
        return OperatorKind.SYNC
    return OperatorKind.COMPUTE


class FragmentPorts:
    """Keep rank exits and every stream tail observable between fragment invocations.

    Each stream's first operation accepts an external clock, even if it already
    has local parents. A root also waits for the preceding rank exit. Only
    reachable input and output pairs become edges in the enclosing schedule.
    """

    def __init__(self, graph: ExecutionGraph, ends: tuple[str, ...]):
        nodes = graph.nodes
        index = {n.name: i for i, n in enumerate(nodes)}
        heads = {}
        tails = {}
        for i, node in enumerate(nodes):
            heads.setdefault(node.stream, i)
            tails[node.stream] = i
        starts = {i: j for j, i in enumerate(heads.values())}
        self.size = len(nodes)
        self.families = Counter(n.family for n in nodes)
        self.width = len(starts)
        exits = tuple(index[k] for k in ends)
        outputs = tuple(dict.fromkeys((*exits, *tails.values())))
        port = {i: j for j, i in enumerate(outputs)}
        self.exits = tuple(port[i] for i in exits)
        self.outputs = outputs
        self.tails = {stream: port[i] for stream, i in tails.items()}
        self.inputs = defaultdict(list)
        for stream, i in heads.items():
            self.inputs[stream.index].append((stream, not nodes[i].depends_on, starts[i]))
        self.instructions = []
        reach = {}
        users = Counter(index[p] for node in nodes for p in node.depends_on)
        users.update(outputs)
        for node in graph.topological_order():
            i = index[node.name]
            parents = tuple(index[k] for k in node.depends_on)
            mask = 1 << starts[i] if i in starts else 0
            release = []
            for parent in parents:
                mask |= reach[parent]
                users[parent] -= 1
                if not users[parent]:
                    release.append(parent)
            reach[i] = mask
            self.instructions.append((i, parents, starts.get(i), tuple(release)))
        order = {i: j for j, (i, *_) in enumerate(self.instructions)}
        self.order = OperatorGraph.build(
            [tuple(order[p] for p in row) for _, row, _, _ in self.instructions],
            [(order[e],) for e in exits],
            [_kind(nodes[i]) for i in order],
            [
                (n.stream.kind, n.stream.index, n.phase.value, n.family, n.name, n.origins)
                for n in (nodes[i] for i in order)
            ],
        )
        self.routes = tuple(
            tuple(j for j, node in enumerate(outputs) if reach[node] & (1 << src)) for src in range(self.width)
        )

    def transfer(self, costs: np.ndarray) -> np.ndarray:
        """Evaluate each joint trial separately. Unreachable pairs stay at negative infinity."""
        if costs.ndim != 2 or costs.shape[1] != self.size or not np.isfinite(costs).all() or np.any(costs < 0):
            raise ValueError("Invalid fragment prices.")
        basis = np.full((self.width, self.width, 1), -np.inf)
        basis[np.arange(self.width), np.arange(self.width)] = 0
        live = {}
        columns = costs.T
        for i, parents, src, release in self.instructions:
            if src is None:
                value = live[parents[0]]
                for parent in parents[1:]:
                    value = np.maximum(value, live[parent])
            else:
                value = basis[src]
                for parent in parents:
                    value = np.maximum(value, live[parent])
            live[i] = value + columns[i]
            for parent in release:
                del live[parent]
        return np.stack([live[i] for i in self.outputs])


class TransferCache:
    """Cache joint longest paths by local order and actual price columns.

    Repricing, first-use effects and expert load modify the columns before this
    lookup. Arrival clocks and trial weights are applied afterwards. No absolute
    time, request ID or mutable price array is kept in the key.
    """

    def __init__(self, capacity=256, max_bytes=16 << 20):
        if capacity < 1 or max_bytes < 1:
            raise ValueError("A transfer cache needs a positive entry and byte budget.")
        self.capacity = capacity
        self.max_bytes = max_bytes
        self.cache = OrderedDict()
        self.bytes = self.hits = self.misses = self.batches = 0

    def _remember(self, key, matrix):
        if matrix.nbytes > self.max_bytes:
            return
        while len(self.cache) >= self.capacity or self.bytes + matrix.nbytes > self.max_bytes:
            self.bytes -= self.cache.popitem(last=False)[1].nbytes
        self.cache[key] = matrix
        self.bytes += matrix.nbytes

    def resolve(self, calls, panels):
        """Batch distinct prices for identical ports and return one matrix per invocation."""
        result = [None] * len(calls)
        known = {}
        pending = defaultdict(dict)
        for i, (ports, panel) in enumerate(zip(calls, panels, strict=True)):
            if panel.ndim != 2 or panel.shape[1] != ports.size or not len(panel):
                raise ValueError("Invalid fragment prices.")
            local = ports, id(panel)
            if local not in known:
                stamp = sha256(np.ascontiguousarray(panel)).digest()
                known[local] = (ports, panel.shape, panel.dtype, stamp)
            key = known[local]
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
                self.hits += 1
            else:
                pending[key[:3]].setdefault(key, []).append(i)
        for (ports, (trials, _), _), group in pending.items():
            # Limit the temporary price buffer even for large or heterogeneous MoE batches.
            items = tuple(group.items())
            size = max(1, (4 << 20) // panels[items[0][1][0]].nbytes)
            for start in range(0, len(items), size):
                batch = items[start : start + size]
                costs = [panels[positions[0]] for _, positions in batch]
                matrices = ports.transfer(costs[0] if len(batch) == 1 else np.concatenate(costs))
                self.batches += 1
                for j, (key, positions) in enumerate(batch):
                    matrix = matrices if len(batch) == 1 else matrices[:, :, j * trials : (j + 1) * trials].copy()
                    matrix.setflags(write=False)
                    self._remember(key, matrix)
                    self.hits += len(positions) - 1
                    self.misses += 1
                    for i in positions:
                        result[i] = matrix
        return result

    def info(self):
        return dict(
            hits=self.hits, misses=self.misses, entries=len(self.cache), bytes=self.bytes, batches=self.batches
        )
