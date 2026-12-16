"""Bind the serial work inside semantic slots, preserving every external port."""

from __future__ import annotations

from collections import Counter

from srl.cost.graph.evidence import digest
from srl.cost.graph.operators import OperatorGraph, OperatorKind

from ..operator_prices import PriceBinding
from .semantics import Port


def _private_release(left, right, events, uses):
    """Do not hide a shared event, a stream fence or a different graph replay."""
    (a, i, j), (b, k, last) = events
    if a != b or i < 0 or k < 0 or j != i or last != k:
        return False
    if i == k:
        return left == right == 1
    return k == i + 1 and uses[a, i] == 1 and left != 1 and right != 1


def _releases(graph, labels):
    if "release_slots" not in graph:
        if "launch_kinds" in graph:
            raise ValueError("Launch kinds require matching release slots.")
        return None
    kinds = graph.get("launch_kinds")
    result = []
    for (_, cells), slots in zip(graph["nodes"], graph["release_slots"], strict=True):
        stamps = []
        for (pid, _), (first, last) in zip(cells, slots, strict=True):
            if first == last == -1:
                continue
            rank = labels[pid][0]
            if (
                first < 0
                or first > last
                or (kinds is not None and not (0 <= rank < len(kinds) and last < len(kinds[rank])))
            ):
                raise ValueError("Invalid rank or host release in a launch binding.")
            stamps.append((rank, first, last))
        result.append(tuple(stamps))
    return tuple(result)


def _slots(graph, ports, releases):
    nodes = graph["nodes"]
    consumers = Counter(p for parents, _ in nodes for p in parents)
    consumers.update(p for exits in graph["ends"] for p in exits)
    kinds = graph.get("launch_kinds")
    uses = Counter((r, i) for row in releases or () for r, a, b in row for i in range(a, b + 1))
    groups, index, depths = [], {}, []

    def continues(p, i):
        if consumers[p] != 1 or len(nodes[p][1]) != 1:
            return False
        left, right = (ports[nodes[j][1][0][0]] for j in (p, i))
        a, b = left.resource, right.resource
        if a[4] is None or a[:2] != b[:2] or a[4] != b[4] or a[5] or b[5]:
            return False
        if kinds is not None:
            events = releases[p] + releases[i]
            if len(events) != 2 or not _private_release(*(kinds[r][start] for r, start, _ in events), events, uses):
                return False
        if left.precedes(right):
            return True
        # A terminal post-reduction epilogue may be fused into the reduction.
        # Bind its private work to the output reader, never to the cross-rank rendezvous.
        sources = nodes[groups[index[p]][0]][0]
        return (
            len(sources) == 1
            and len(nodes[sources[0]][1]) > 1
            and a[2] == "compute"
            and a[3].startswith("fx/")
            and not any(a[6:])
            and b[2] == "logits"
            and b[3].startswith("runner/")
        )

    for i, (parents, cells) in enumerate(nodes):
        if len(parents) == len(cells) == 1 and continues(parents[0], i):
            index[i] = index[parents[0]]
            groups[index[i]].append(i)
        else:
            index[i] = len(groups)
            groups.append([i])
            depths.append(1 + max((depths[index[p]] for p in parents), default=-1))

    def public_key(i):
        # Folded depth and public streams keep private launch counts out of the ready order.
        cells = nodes[groups[i][-1]][1]
        resources = (ports[pid].resource for pid, _ in cells)
        return depths[i], tuple((r[0], r[4], r[3], r[2]) for r in resources)

    ordered = tuple(tuple(groups[i]) for i in sorted(range(len(groups)), key=public_key))
    return ordered, {packet: i for i, group in enumerate(ordered) for packet in group}


def _contract(graph, slots, groups, index, releases):
    nodes = graph["nodes"]
    parents = [tuple(sorted(index[p] for p in nodes[group[0]][0])) for group in groups]
    exits = [tuple(sorted(index[p] for p in row)) for row in graph["ends"]]
    resources = [tuple(slots[k].resource for k, _ in nodes[group[-1]][1]) for group in groups]
    kinds = [OperatorKind.COLLECTIVE if len(row) > 1 or row[0][5] else OperatorKind.COMPUTE for row in resources]
    # Only shared native replay boundaries are public. Direct submission ordinals stay in prices.
    issues, ports = {}, []
    for rank, launches in enumerate(graph.get("launch_kinds", ())):
        replays = (i for i, kind in enumerate(launches) if kind == 1)
        issues[rank] = {slot: n for n, slot in enumerate(replays)}
    for group, row in zip(groups, resources, strict=True):
        stamps = releases[group[-1]] if issues else ()
        replay = {r: issues[r].get(a) for r, a, b in stamps if a == b}
        ports.append(tuple(replay.get(item[0]) for item in row))
    return parents, exits, kinds, resources, ports


class ScheduleTemplates:
    """Keep the deployment's operator orders separate from timing and kernel evidence."""

    def __init__(self):
        self.orders: dict[str, OperatorGraph] = {}
        self.bindings: dict[str, PriceBinding] = {}
        self.modes: dict[str, dict[int, OperatorGraph]] = {}
        self.joint = {}
        self.projections = {}
        self._contracts = {}

    def resolve(self, graph, labels) -> PriceBinding:
        releases = _releases(graph, labels)
        ports = {pid: Port.from_label(labels[pid]) for _, cells in graph["nodes"] for pid, _ in cells}
        groups, index = _slots(graph, ports, releases)
        contract = _contract(graph, ports, groups, index, releases)
        signature = digest(contract)
        if signature not in self._contracts:
            self._contracts[signature] = OperatorGraph.build(*contract)
        order = self._contracts[signature]
        activities = [
            [tuple(s[0] for s in labels[pid][4]) if len(labels[pid]) > 4 else () for pid, _ in cells]
            for _, cells in graph["nodes"]
        ]
        key = digest((signature, groups, releases, graph.get("launch_kinds"), activities))
        if key not in self.bindings:
            self.bindings[key] = PriceBinding(order, groups, releases)
        return self.bindings[key]
