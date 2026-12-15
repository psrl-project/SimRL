"""Intern operator dependencies separately from launch bindings and timing data."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from srl.cost.graph.evidence import digest
from srl.cost.graph.operators import OperatorGraph, OperatorKind, OperatorTime


def _lane(label):
    return label[6][0] if len(label) > 6 and isinstance(label[6], (list, tuple)) else None


def _signature(label):
    # Channel membership and the routed layer are visible to consumers.
    channel = label[5] if len(label) > 5 else None
    group = None if not channel else (tuple(channel[0]), channel[1].split("/")[0])
    return (*label[:4], _lane(label), group, *label[7:])


def _private_pair(a, b, slots, launches):
    """Recognize only lane-local GEMM work with a proven private temporary."""
    if _lane(a) is None or _signature(a) != _signature(b) or a[5] or b[5]:
        return False
    if a[6][1] + 1 != b[6][1] or len(a[4]) != 1 or len(b[4]) != 1:
        return False
    (first, last), (next_first, next_last) = slots
    if first < 0 or first != last or next_first != next_last:
        return False
    left, right = a[4][0], b[4][0]
    if left[0] == right[0] == "kernel" and "splitK" in left[1] and "splitKreduce" in right[1]:
        return first == next_first and launches[first] == 1
    if (a[2], a[3], left[0], right[0]) != ("logits", "runner/aten::mm", "gpu_memset", "kernel"):
        return False
    return next_first == first + 1 and (launches[first], launches[next_first]) == (4, 2)


def _groups(graph, labels):
    nodes = graph["nodes"]
    uses = Counter(p for parents, _ in nodes for p in parents)
    uses.update(p for row in graph["ends"] for p in row)
    slots = graph.get("release_slots")
    launches = graph.get("launch_kinds")
    joined = {}
    deleted = set()
    if slots is not None and launches is not None:
        # A private workspace launch may still be a public release for a different stream.
        references = Counter(
            (labels[pid][0], stamp)
            for (_, entries), row in zip(nodes, slots, strict=True)
            for (pid, _), (first, last) in zip(entries, row, strict=True)
            for stamp in range(first, last + 1)
        )
        for i, (parents, cells) in enumerate(nodes):
            if len(cells) != 1 or len(parents) != 1:
                continue
            p = parents[0]
            left = nodes[p][1]
            if len(left) != 1 or uses[p] != 1 or p in deleted or p in joined:
                continue
            a, b = labels[left[0][0]], labels[cells[0][0]]
            if slots[p][0] != slots[i][0] and references[a[0], slots[p][0][0]] != 1:
                continue
            if _private_pair(a, b, (slots[p][0], slots[i][0]), launches[a[0]]):
                joined[p] = (p, i)
                deleted.add(i)
    return tuple(joined.get(i, (i,)) for i in range(len(nodes)) if i not in deleted)


def _kind(row):
    if len(row) > 1 or any(len(label) > 5 and label[5] for label in row):
        return OperatorKind.COLLECTIVE
    if len(row[0]) > 4 and any(s[0] in ("gpu_memcpy", "memcpy", "gpu_memset") for s in row[0][4]):
        return OperatorKind.TRANSFER
    return OperatorKind.COMPUTE


def _contract(graph, labels, groups, releases):
    nodes = graph["nodes"]
    index = {i: j for j, group in enumerate(groups) for i in group}
    parents = [tuple(index[p] for p in nodes[group[0]][0]) for group in groups]
    exits = [tuple(index[p] for p in row) for row in graph["ends"]]
    rows = [[labels[k] for k, _ in nodes[group[-1]][1]] for group in groups]
    resources = [tuple(_signature(label) for label in row) for row in rows]
    # A private clear and its GEMM occupy one external host position. The
    # binding still keeps both timestamps, including a late second release.
    hidden = set()
    stamps = ()
    if releases is not None and "launch_kinds" not in graph:
        stamps = releases
    elif releases is not None:
        for group in groups:
            if len(group) > 1 and releases[group[0]] != releases[group[-1]]:
                hidden.add(releases[group[0]][0][:2])
        launch_ids = {}
        issues = []
        for r, kinds in enumerate(graph["launch_kinds"]):
            visible = []
            for j, value in enumerate(kinds):
                launch_ids[r, j] = len(visible)
                if (r, j) not in hidden:
                    visible.append(value)
            issues.append(tuple(visible))
        stamps = (
            tuple(issues),
            tuple(
                tuple((r, launch_ids[r, a], launch_ids[r, b]) for r, a, b in releases[group[-1]]) for group in groups
            ),
        )
    return OperatorGraph.build(parents, exits, tuple(_kind(row) for row in rows), resources, stamps)


@dataclass(frozen=True)
class ScheduleTemplate:
    """Bind one immutable operator order to its physical evidence."""

    order: OperatorGraph
    groups: tuple[tuple[int, ...], ...]
    releases: tuple[tuple[tuple[int, int, int], ...], ...] | None

    @property
    def identity(self):
        return self.order.identity

    def _price_pairs(self, graph, values, offsets):
        """Compose serial service without dropping any internal host release."""
        if offsets is not None and self.releases is None:
            raise ValueError("A priced submission needs the matching launch positions.")
        nodes = graph["nodes"]
        for group in self.groups:
            service = finish = 0.0
            for i in group:
                cells = nodes[i][1]
                if len(cells) == 1:
                    pid, grid = cells[0]
                    duration = values[pid, tuple(grid)]
                else:
                    duration = min(values[k, tuple(grid)] for k, grid in cells)
                submitted = 0.0
                if offsets is not None:
                    for rank, first, last in self.releases[i]:
                        finish = max(finish, offsets[rank][first])
                        submitted = max(submitted, offsets[rank][last])
                finish = max(submitted, finish + duration)
                service += duration
            yield service, finish

    def times(self, graph, values, offsets):
        """Materialize named operator prices only for preparation or replay compilation."""
        return (OperatorTime(*pair) for pair in self._price_pairs(graph, values, offsets))

    def run(self, graph, values, offsets):
        clocks = self.order.finish_times(self._price_pairs(graph, values, offsets))
        return [t / 1000 for t in clocks]


class ScheduleTemplates:
    """Reuse observable orders across distinct implementation and timing panels."""

    def __init__(self):
        self.orders: dict[str, OperatorGraph] = {}
        self.bindings: dict[str, ScheduleTemplate] = {}

    def resolve(self, graph, labels) -> ScheduleTemplate:
        groups = _groups(graph, labels)

        def slot(pid):
            label = labels[pid]
            return (*label[:4], tuple(s[0] for s in label[4]) if len(label) > 4 else None, *label[5:])

        nodes = [(parents, [slot(pid) for pid, _ in cells]) for parents, cells in graph["nodes"]]
        key = digest((dict(graph, nodes=nodes), groups))
        if key not in self.bindings:
            releases = None
            if "release_slots" in graph:
                releases = tuple(
                    tuple(
                        (labels[pid][0], first, last)
                        for (pid, _), (first, last) in zip(cells, stamps, strict=True)
                        if first >= 0
                    )
                    for (_, cells), stamps in zip(graph["nodes"], graph["release_slots"], strict=True)
                )
            order = _contract(graph, labels, groups, releases)
            shared = self.orders.setdefault(order.identity, order)
            self.bindings[key] = ScheduleTemplate(shared, groups, releases)
        return self.bindings[key]
