"""Match isolated projection measurements to physical launches in the support graphs."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from srl.cost.graph.evidence import digest

from ..coverage import MissingPrice, NeedCalibration, projection_requests
from .launch_groups import compatible, region_plan
from .parametric import skeleton


def index_projections(domain, artifacts):
    index = {}
    workers = {v["rank"]: v for v in domain["ranks"]}
    for artifact in artifacts:
        body = artifact["body"]
        if (
            artifact["schema"] != "workload.projections.v1"
            or digest(body) != artifact["sha256"]
            or body["deployment"] != digest(domain)
        ):
            raise ValueError("Corrupt or incompatible local measurements.")
        for table in body["tables"]:
            rank = table["rank"]
            if any(table[k] != workers[rank][k] for k in ("gpu", "uuid")) or any(
                table[k] != domain[k] for k in ("cuda", "torch")
            ):
                raise ValueError("Projection probe is from another rank or backend.")
            for row in table["rows"]:
                key = (rank, tuple(row["shape"]))
                if not row["launches"] or not math.isfinite(row["us"]) or row["us"] <= 0 or key in index:
                    raise ValueError("Duplicated or invalid local price.")
                index[key] = row
    return index


def owner_slots(graph, labels):
    result = defaultdict(dict)
    for i, (_, cells) in enumerate(graph["nodes"]):
        for j, (pid, scale) in enumerate(cells):
            label = labels[pid]
            result[label[0], label[3]][tuple(label[6])] = ((i, j), label[4], scale)
    return result


def match_launches(slots, launches):
    """Find contiguous, single-lane, single-issue packets for an isolated linear operator."""
    matches = []
    for lane, start in sorted(slots):
        positions = []
        for offset, (signature, volume) in enumerate(launches):
            packet = slots.get((lane, start + offset))
            if packet is None or packet[1] != [signature] or list(packet[2]) != [volume]:
                break
            positions.append(packet[0])
        else:
            matches.append(tuple(positions))
    return matches


def _ordered(info, names):
    """Require a real tensor or state path between otherwise indistinguishable projections."""
    for previous, name in zip(names, names[1:]):
        active = [name]
        seen = set()
        while active:
            child = active.pop()
            if child in seen:
                continue
            seen.add(child)
            active.extend(info["tensor_edges"][child])
            active.extend(info["state_edges"][child])
        if previous not in seen:
            return False
    return True


def resolve_projections(program, layout, anchors):
    """Validate the local backend against complete regions on both sides of the new size."""
    target = program.program.projections(layout)
    nearby = anchors[2:4]
    known = [program.program.projections(a.layout) for a in nearby]
    book = program.projections
    missing = {
        (slot[0], shape)
        for shapes in [target, *known]
        for slot, shape in shapes.items()
        if (slot[0], shape) not in book
    }
    if missing:
        raise NeedCalibration("isolated projection for " + layout.dispatch, projection_requests(missing))
    return {key: book[key[0], value] for key, value in target.items()}


def _projection_map(program, anchors):
    nearby = anchors[2:4]
    known = [program.program.projections(a.layout) for a in nearby]
    book = program.projections
    positions = [owner_slots(a.graph, a.model.labels) for a in nearby]
    assignments = [{}, {}]
    for side, (specs, packets) in enumerate(zip(known, positions, strict=True)):
        matches = defaultdict(list)
        for slot, shape in specs.items():
            rank, owner, name = slot
            reference = book[rank, shape]
            candidates = tuple(match_launches(packets[rank, owner], reference["launches"]))
            matches[rank, owner, candidates].append(name)
        for (rank, owner, hits), names in matches.items():
            info = program.program.ranks[rank][owner]
            if len(hits) != len(names) or not _ordered(info, names):
                continue
            slots = packets[rank, owner]
            lanes = {lane for (lane, _), (pos, _, _) in slots.items() if any(pos in seq for seq in hits)}
            if len(lanes) != 1:
                continue
            for indices, name in zip(hits, names, strict=True):
                for pos in indices:
                    if pos in assignments[side]:
                        raise MissingPrice(f"Ambiguous projection mapping at {owner}/{name}.")
                    assignments[side][pos] = (rank, owner, name)
    if set(assignments[0].values()) != set(assignments[1].values()):
        raise MissingPrice("Inconsistent projection ownership across probes.")
    return assignments


def prepare_interval(program, anchors):
    """Verify the two physical sides once for all target sizes bracketed by the same observations."""
    assignments = _projection_map(program, anchors)
    frames = []
    widths = []
    for i, a in enumerate(anchors):
        side = int(i >= 3)
        template = anchors[2 + side]
        if skeleton(a.graph) != skeleton(template.graph):
            raise ValueError("A supporting interval crosses an unverified topology.")
        mapping = assignments[side]
        frame = region_plan(a.graph, a.model.labels, mapping)
        frames.append(frame)
        widths.append(Counter(mapping.values()))
    if not compatible(frames):
        raise ValueError("The projection bundles do not explain all changing dependencies.")
    return frames, assignments, widths


def expert_axis(item, label):
    experts = item.model.bank.get("experts")
    if not experts or len(label) != 8 or not label[7]:
        return None
    axes = set()
    for profile in experts["profiles"].values():
        row = profile.get(str(label[0]), {}).get(label[7])
        if row is None or not 0 < row["top_k"] <= len(row["counts"]):
            raise ValueError("missing or invalid expert configuration")
        axes.add((len(row["counts"]), row["top_k"]))
    if len(axes) != 1:
        raise ValueError("conflicting expert configuration")
    return axes.pop()


def router_projection(program, anchors, layout, frames, positions, name, label):
    """Resolve a hidden router only after its isolated launches uniquely match every support graph."""
    if len(label) != 8 or label[2] != "compute" or label[5] is not None or not label[7]:
        raise ValueError("unresolved physical implementation")
    rank, owner, layer = label[0], label[3], label[7]
    axes = {expert_axis(a, label) for a in anchors}
    if None in axes or len(axes) != 1:
        raise ValueError("unknown expert axis")
    experts, _ = axes.pop()
    shapes = []
    for size in [layout.ranks[rank].padded, *(a.layout.ranks[rank].padded for a in anchors)]:
        operand = program.program.router_operand(rank, owner, layer, size)
        if operand is None:
            raise ValueError("unresolved router interface")
        rows, hidden, dtype = operand
        shapes.append((rank, (rows, experts, hidden, dtype)))
    missing = set(shapes) - program.projections.keys()
    if missing:
        raise NeedCalibration("isolated MoE projection", projection_requests(missing))
    probes = [program.projections[key] for key in shapes]
    if any(len(row["launches"]) != 1 for row in probes):
        raise ValueError("unsupported multi-issue router")
    for i, (a, frame, probe) in enumerate(zip(anchors, frames, probes[1:], strict=True)):
        if i not in positions:
            positions[i] = owner_slots(a.graph, a.model.labels)
        hits = match_launches(positions[i][rank, owner], probe["launches"])
        if hits != [tuple(frame.slots[name])]:
            raise ValueError("isolated router does not uniquely match its physical slot")
        ((node, packet),) = hits[0]
        first, last = a.graph["release_slots"][node][packet]
        if first < 0 or first != last or a.graph["launch_kinds"][rank][first] != 2:
            raise ValueError("router is not independently issued")
    signature, volume = probes[0]["launches"][0]
    result = [*label[:4], [signature], *label[5:]]
    return result, [volume], probes[0]["us"], "router_projection"
