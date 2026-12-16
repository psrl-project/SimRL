"""Project operator ports onto fixed rank programs and link their collective calls."""

from __future__ import annotations

from collections import Counter, defaultdict
from graphlib import TopologicalSorter

from srl.cost.graph.operators import OperatorGraph, OperatorKind

from ..coverage import MissingGraph, request


def check(registry, mode, rank, fragment):
    """Reject contradictory observations instead of indexing a second graph by workload."""
    if (
        mode not in {"NONE", "PIECEWISE", "FULL"}
        or len(fragment.exits) != 1
        or any(len(row) != 1 or row[0][:2] != (rank, mode) for row in fragment.resources)
    ):
        raise ValueError(f"Invalid rank graph for rank {rank}, mode {mode!r}.")
    ranks = registry.modes.get(mode, {})
    if rank in ranks and ranks[rank].identity != fragment.identity:
        raise MissingGraph(
            f"Conflicting public dependencies for rank {rank}, mode {mode}.",
            tasks=[request("dependency", rank=rank, mode=mode)],
        )


def register(registry, fragments):
    """Check the entire observation before publishing any new rank mode."""
    for mode, rank, fragment in fragments:
        check(registry, mode, rank, fragment)
    for mode, rank, fragment in fragments:
        registry.modes.setdefault(mode, {}).setdefault(rank, fragment)


def project(order):
    """Separate local dependencies from rendezvous ports, retaining every causal edge."""
    positions = [{} for _ in order.exits]
    memberships = []
    for i, row in enumerate(order.resources):
        members = tuple(sorted(item[0] for item in row))
        if len(set(members)) != len(row) or any(r < 0 or r >= len(positions) for r in members):
            raise ValueError("Invalid collective participants.")
        for r in members:
            positions[r][i] = len(positions[r])
        memberships.append(members)
        if any(not set(members).intersection(memberships[p]) for p in order.parents[i]):
            raise ValueError("Cross-rank dependency without a communication port.")

    for r, local in enumerate(positions):
        parents, resources, kinds, ports = [], [], [], []
        for i in local:
            row = order.resources[i]
            j = next(j for j, item in enumerate(row) if item[0] == r)
            slot = row[j]
            if len(row) > 1:
                channel = slot[5]
                if not channel or tuple(sorted(channel[0])) != memberships[i]:
                    raise ValueError("Missing collective participants or operation.")
            parents.append(tuple(sorted(local[p] for p in order.parents[i] if p in local)))
            resources.append((slot,))
            kinds.append(order.kinds[i])
            ports.append((order.submissions[i][j],))
        if any(i not in local for i in order.exits[r]):
            raise ValueError("Invalid rank completion.")
        exits = [tuple(local[i] for i in order.exits[r])]
        yield OperatorGraph.build(parents, exits, kinds, resources, ports), tuple(local)


def _ports(rank, order):
    counts = Counter()
    for i, kind in enumerate(order.kinds):
        if kind != OperatorKind.COLLECTIVE:
            yield (rank,), i
            continue
        members, _ = order.resources[i][0][5]
        if rank not in members or len(set(members)) != len(members) or len(members) < 2:
            raise ValueError("Invalid collective membership.")
        yield members, counts[members]
        counts[members] += 1


def link(registry, modes):
    """Link a rank mode vector once, independently of dispatch sizes and prices."""
    if modes in registry.joint:
        return registry.joint[modes]
    try:
        fragments = [registry.modes[mode][r] for r, mode in enumerate(modes)]
    except KeyError as exc:
        raise ValueError("Unknown execution order for this CUDA Graph mode.") from exc
    keys = [tuple(_ports(r, frag)) for r, frag in enumerate(fragments)]
    deps = defaultdict(set)
    locations = defaultdict(list)
    for r, frag in enumerate(fragments):
        for i, key in enumerate(keys[r]):
            deps[key].update(keys[r][p] for p in frag.parents[i])
            locations[key].append((r, i))
    order = tuple(TopologicalSorter(deps).static_order())
    indices = {key: j for j, key in enumerate(order)}
    parents, resources, kinds, ports = [], [], [], []
    for key in order:
        sites = locations[key]
        slots = tuple(fragments[r].resources[i][0] for r, i in sites)
        if tuple(sorted(key[0])) != tuple(r for r, _ in sites) or len({s[5] for s in slots}) != 1:
            raise ValueError("Ranks disagree on collective partners or operation.")
        parents.append(tuple(sorted(indices[p] for p in deps[key])))
        resources.append(slots)
        kinds.append(fragments[sites[0][0]].kinds[sites[0][1]])
        ports.append(tuple(fragments[r].submissions[i][0] for r, i in sites))
    exits = [tuple(indices[keys[r][i]] for i in frag.exits[0]) for r, frag in enumerate(fragments)]
    joint = OperatorGraph.build(parents, exits, kinds, resources, ports)
    registry.orders[joint.identity] = joint
    mapping = tuple(tuple(indices[k] for k in row) for row in keys)
    registry.joint[modes] = joint, mapping
    return joint, mapping


def bind_ranks(registry, plan):
    """Match each new public order once, regardless of its private launch count."""
    if plan.identity not in registry.projections:
        ranks = list(project(plan.order))
        modes = tuple(frag.resources[0][0][1] for frag, _ in ranks)
        register(registry, [(modes[r], r, frag) for r, (frag, _) in enumerate(ranks)])
        joint, mapping = link(registry, modes)
        indices = [None] * len(joint.parents)
        for (_, slots), positions in zip(ranks, mapping, strict=True):
            for source, target in zip(slots, positions, strict=True):
                if indices[target] is not None and indices[target] != source:
                    raise ValueError("Unpaired collective price groups.")
                indices[target] = source
        registry.projections[plan.identity] = modes, tuple(indices)
    modes, indices = registry.projections[plan.identity]
    return modes, tuple(plan.groups[i] for i in indices)
