"""Compare launch graphs across backends which issue multiple kernels for one projection."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class RegionPlan:
    """A physical graph indexed by its logical slots, preserving the original device dependencies."""

    slots: dict
    nodes: tuple
    parents: dict
    ends: tuple
    releases: dict
    issues: tuple


def region_plan(graph, labels, bundles):
    """
    Collapse independently verified projections only for comparing region interfaces.

    A bundle must represent a consecutive lane-local launch sequence. The selected
    implementation will still execute and charge every original physical activity.
    """
    slots = {}
    members = []
    by_owner = defaultdict(list)
    compressed = defaultdict(dict)
    kinds = graph["launch_kinds"]
    for i, (_, cells) in enumerate(graph["nodes"]):
        participants = []
        for j, (pid, _) in enumerate(cells):
            label = labels[pid]
            rank, owner = label[0], label[3]
            lane, ordinal = label[6]
            identity = (rank, owner, lane)
            participants.append(identity)
            pos = (i, j)
            by_owner[identity].append((ordinal, pos))
            if pos not in bundles:
                continue
            first, last = graph["release_slots"][i][j]
            if len(cells) != 1 or first < 0 or first != last or label[5] is not None:
                raise ValueError("A projection cannot cross a rendezvous, replay or copy.")
            signatures = [sig[0] for sig in label[4]]
            if (kinds[rank][first], signatures) not in ((2, ["kernel"]), (4, ["gpu_memset"])):
                raise ValueError("Projection activity and CUDA submission kind disagree.")
            compressed[rank][first] = bundles[pos]
        members.append(participants)

    slot_of = {}
    for identity, launches in by_owner.items():
        previous = None
        seen = set()
        index = -1
        for _, pos in sorted(launches):
            name = bundles.get(pos, pos)
            if name != previous:
                if name in seen:
                    raise ValueError("Nonconsecutive physical slots for one projection.")
                index += 1
                seen.add(name)
            previous = name
            logical = (*identity, index)
            slots.setdefault(logical, []).append(pos)
            slot_of[pos] = logical

    # Some GEMMs clear a workspace before launching. Validate the entire lane-local
    # bundle and keep both physical operations in the selected schedule.
    for positions in slots.values():
        if positions[0] not in bundles:
            continue
        tags = [labels[graph["nodes"][i][1][j][0]][4][0][0] for i, j in positions]
        if tags[-1] != "kernel" or "gpu_memset" in tags[1:]:
            raise ValueError("A projection setup must precede its kernel.")

    issues = []
    issued = []
    for rank, launches in enumerate(kinds):
        order = []
        physical = {}
        last = None
        for slot, kind in enumerate(launches):
            marker = compressed[rank].get(slot, slot)
            if marker != last:
                order.append(kind)
            physical[slot] = len(order) - 1
            last = marker
        issues.append(tuple(order))
        issued.append(physical)
    releases = {}
    nodes = tuple(tuple(slot_of[i, j] for j in range(len(row))) for i, row in enumerate(members))
    parents = defaultdict(set)
    for i, (deps, cells) in enumerate(graph["nodes"]):
        here = nodes[i]
        parents[here].update(nodes[p] for p in deps if nodes[p] != here)
        for j in range(len(cells)):
            key = slot_of[i, j]
            left, right = graph["release_slots"][i][j]
            stamps = issued[key[0]]
            value = (stamps.get(left, -1), stamps.get(right, -1))
            if releases.setdefault(key, value) != value:
                raise ValueError("A projection spans multiple independent submission groups.")
    ends = tuple(frozenset(nodes[i] for i in row) for row in graph["ends"])
    return RegionPlan(slots, nodes, dict(parents), ends, releases, tuple(issues))


def compatible(plans):
    first = plans[0]
    return all(
        other.slots.keys() == first.slots.keys()
        and other.parents == first.parents
        and other.ends == first.ends
        and other.releases == first.releases
        and other.issues == first.issues
        for other in plans[1:]
    )
