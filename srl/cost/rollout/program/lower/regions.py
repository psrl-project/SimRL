"""Check compiler regions, physical slots and communication before publishing a distributed program."""

from __future__ import annotations

from collections import Counter, defaultdict


def _verify_rank(owners, regions, channels, ancestors):
    views = {"getitem", "view", "reshape", "transpose", "permute", "detach", "alias", "squeeze", "unsqueeze"}
    pure = set()
    payloads = Counter()
    for owner, info in regions.items():
        if owner not in owners:
            if info["states"] or any(op.rsplit(".", 1)[-1] not in views for _, op in info["operators"]):
                raise ValueError(f"Unclaimed compiler partition {owner!r}.")
            pure.add(owner)
        for _, kind, _, _ in info["interface"]["collectives"]:
            payloads[owner, kind] += 1
    if payloads != channels:
        raise ValueError(f"Unmatched FX collective slots: {payloads - channels}, {channels - payloads}.")

    visited = {}

    def check(name, active):
        if name in active or name not in regions:
            raise ValueError(f"Unknown or cyclic FX dependency {name!r}.")
        if name in visited:
            return visited[name]
        required = 0
        for parent in regions[name]["parents"]:
            required |= check(parent, active | {name})
        emitted = 0
        for i in owners.get(name, ()):
            if required & ~ancestors[i]:
                raise ValueError(f"Missing tensor or state dependency for {name!r}.")
            emitted |= 1 << i
        visited[name] = emitted or required
        return visited[name]

    for name in regions:
        check(name, set())
    return sorted(pure)


def verify_regions(graph, labels, ranks):
    """Require full participation, causal launches and one physical owner for every activity."""
    size = len(ranks)
    if not graph["nodes"] or len(graph["ends"]) != size:
        raise ValueError("Missing distributed output.")
    owners = [defaultdict(list) for _ in ranks]
    channels = [Counter() for _ in ranks]
    lanes = defaultdict(set)
    submission = graph.get("launch_kinds")
    if submission is not None and (len(submission) != size or len(graph["nodes"]) != len(graph["release_slots"])):
        raise ValueError("Missing rank launch sequence.")
    launches = [set() for _ in ranks]
    ancestors = []
    activities = 0
    all_ranks = []
    for i, (parents, cells) in enumerate(graph["nodes"]):
        if any(p < 0 or p >= i for p in parents) or not cells or len(set(parents)) != len(parents):
            raise ValueError("Noncausal or empty physical node.")
        bits = 0
        for p in parents:
            bits |= ancestors[p] | (1 << p)
        ancestors.append(bits)
        members = sorted(labels[pid][0] for pid, _ in cells)
        if len(set(members)) != len(members):
            raise ValueError("Duplicate rank at a collective.")
        all_ranks.append(members)
        if submission is not None and len(graph["release_slots"][i]) != len(cells):
            raise ValueError("Invalid per-node launch membership.")
        operations = set()
        for j, (pid, scale) in enumerate(cells):
            rank, _, _, owner, kernels, channel, slot, *_ = labels[pid]
            if not 0 <= rank < size or not kernels or len(kernels) != len(scale):
                raise ValueError(f"Missing launch geometry at {owner!r}.")
            if channel:
                if sorted(channel[0]) != members or len(members) <= 1:
                    raise ValueError("Missing collective participant.")
                op = channel[1].split("/")[0].replace("_", "")
                operations.add(op)
                if owner.startswith("fx/") and op not in {"dispatch", "combine"}:
                    channels[rank][owner, op] += 1
            elif len(members) != 1:
                raise ValueError("Missing collective operation.")
            if owner.startswith("fx/"):
                if owner not in ranks[rank]:
                    raise ValueError(f"Missing FX owner {owner!r}.")
                owners[rank][owner].append(i)
            elif not owner.startswith("runner/"):
                raise ValueError(f"Unclassified physical owner {owner!r}.")
            lane, number = slot
            emitted = lanes[rank, owner, lane]
            if number in emitted:
                raise ValueError(f"Duplicate physical slot at {owner!r}.")
            emitted.add(number)
            activities += sum(k[0] != "boundary" for k in kernels)
            if submission is not None:
                start, end = graph["release_slots"][i][j]
                if kernels[0][0] == "boundary" and (start, end) == (-1, -1):
                    continue
                if not 0 <= start <= end < len(submission[rank]):
                    raise ValueError("Invalid host release edge.")
                launches[rank].update(range(start, end + 1))
        if len(operations) > 1:
            raise ValueError("Collective partners disagree on their operation.")
    if any(values != set(range(len(values))) for values in lanes.values()):
        raise ValueError("Gap in a compiler launch sequence.")
    views = []
    reachable = 0
    for r, ends in enumerate(graph["ends"]):
        if not ends or any(i < 0 or i >= len(ancestors) or r not in all_ranks[i] for i in ends):
            raise ValueError("Invalid rank completion.")
        for i in ends:
            reachable |= ancestors[i] | (1 << i)
        if submission is not None and launches[r] != set(range(len(submission[r]))):
            raise ValueError("Unbound host launch.")
        views.append(_verify_rank(owners[r], ranks[r], channels[r], ancestors))
    if reachable.bit_count() != len(ancestors):
        raise ValueError("Physical work does not reach a rank completion.")
    return dict(views=views, activities=activities, regions=sum(map(len, owners)), nodes=len(ancestors))
