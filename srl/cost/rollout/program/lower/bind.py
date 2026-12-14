"""Rebind the FX interfaces and lower verified physical regions at an unseen shape."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

from srl.cost.graph.evidence import digest
from srl.cost.rollout.program.lower.launch_groups import compatible, region_plan
from srl.cost.rollout.program.lower.parametric import (
    differing_regions,
    grid_rule,
    nearby_prefills,
    periodic_volume,
    skeleton,
    support,
    tiled_volume,
)
from srl.cost.rollout.program.lower.regions import verify_regions

from ..coverage import MissingPrice, NeedCalibration, projection_requests, request
from ..lower.physical import axes
from ..pricing import WorkloadPrices
from ..submission import price_state


@dataclass
class Anchor:
    layout: object
    model: WorkloadPrices
    graph: dict
    values: dict
    source: str

    @property
    def size(self):
        return self.layout.ranks[0].padded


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


def _blend(left, right, weight):
    if isinstance(left, list):
        return [_blend(a, b, weight) for a, b in zip(left, right, strict=True)]
    return (1 - weight) * left + weight * right


def _cadence(anchors, layout, graph_key):
    """Retain joint samples, including compilation variability, for the chosen issue sequence."""
    if not all("submission" in a.model.body for a in anchors):
        raise MissingPrice("submission cadence for " + layout.dispatch)
    table, states = {}, {}
    regimes = ["startup", "first_dispatch", "initial_startup", "initial_first_dispatch", "repeated"]
    for state in regimes:
        samples = []
        counts = Counter()
        for item in anchors:
            sub = item.model.body["submission"]
            try:
                stamps = item.model._submission_offsets(item.layout.features, item.graph, state)
            except MissingPrice:
                continue
            if stamps is None:
                continue
            samples.append(stamps)
            counts[price_state(sub, item.layout.dispatch, state)] += 1
        if len(samples) >= 2:
            table[state] = samples
            states[state] = dict(counts)
    if "repeated" not in table:
        raise MissingPrice("independent repeated submission cadence for " + layout.dispatch)
    return dict(
        lifecycle="paired",
        offsets_us={layout.dispatch: {graph_key: table["repeated"][0]}},
        regimes_us={layout.dispatch: {graph_key: table}},
        calibration_states=states,
    )


def _owner_slots(graph, labels):
    result = defaultdict(dict)
    for i, (_, cells) in enumerate(graph["nodes"]):
        for j, (pid, scale) in enumerate(cells):
            label = labels[pid]
            result[label[0], label[3]][tuple(label[6])] = ((i, j), label[4], scale)
    return result


def _match(slots, launches):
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


def _projection_map(program, layout, anchors):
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
    positions = [_owner_slots(a.graph, a.model.labels) for a in nearby]
    assignments = [{}, {}]
    for side, (specs, packets) in enumerate(zip(known, positions, strict=True)):
        matches = defaultdict(list)
        for slot, shape in specs.items():
            rank, owner, name = slot
            reference = book[rank, shape]
            candidates = tuple(_match(packets[rank, owner], reference["launches"]))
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
    return assignments, {key: book[key[0], value] for key, value in target.items()}


def _align(anchors, assignments, projections, layout):
    frames = []
    choices = []
    for i, a in enumerate(anchors):
        side = int(i >= 3)
        template = anchors[2 + side]
        if skeleton(a.graph) != skeleton(template.graph):
            raise ValueError("A supporting interval crosses an unverified topology.")
        mapping = assignments[side]
        frame = region_plan(a.graph, a.model.labels, mapping)
        frames.append(frame)
        counts = Counter(mapping.values())
        if all(len(projections[k]["launches"]) == count for k, count in counts.items()):
            choices.append(i)
    if not compatible(frames) or not choices:
        raise ValueError("The projection bundles do not explain all changing dependencies.")
    selected = min(choices, key=lambda i: abs(anchors[i].size - layout.ranks[0].padded))
    return frames, selected, choices


def _queries(layout):
    return tuple((c < p, q) for c, p, q in layout.ranks[0].rows)


def _expert_axis(item, label):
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


def _geometry_key(label):
    return digest([*label[:6], label[6][0], *label[7:]])


@lru_cache(maxsize=8)
def _grids(model):
    lines = defaultdict(set)
    identities = {}
    for dispatch, variants in model.bank["variants"].items():
        if "@" in dispatch:
            continue
        mode, phase, padded, _ = dispatch.split("/")
        for key in {key for _, key in variants}:
            for _, cells in model.graphs[key]["nodes"]:
                for pid, volumes in cells:
                    if len(volumes) == 1:
                        if pid not in identities:
                            identities[pid] = _geometry_key(model.labels[pid])
                        lines[identities[pid], phase].add((int(padded), volumes[0]))
    return lines


def _volume(anchors, layout, label, column):
    points = tuple((a.size, v) for a, v in zip(anchors, column, strict=True))
    target = layout.ranks[0]
    triton = len(label[4]) == 1 and label[4][0][1].startswith("triton_")
    extended = set(points)
    if triton:
        key = (_geometry_key(label), target.phase)
        extended.update(*(_grids(m)[key] for m in {a.model for a in anchors}))
    try:
        rule = grid_rule(points)
    except ValueError:
        rule = None
    if rule and all(rule(t) == v for t, v in extended):
        return rule(target.padded)
    if triton:
        return periodic_volume(tuple(sorted(extended)), target.padded, (points[2][0], points[3][0]))
    samples = tuple((_queries(a.layout), v) for a, v in zip(anchors, column, strict=True))
    return tiled_volume(samples, _queries(layout), _expert_axis(anchors[0], label))


def _router_projection(program, anchors, layout, frames, positions, name, label):
    """Resolve a hidden router only after its isolated launches uniquely match every support graph."""
    if len(label) != 8 or label[2] != "compute" or label[5] is not None or not label[7]:
        raise ValueError("unresolved physical implementation")
    rank, owner, layer = label[0], label[3], label[7]
    axes = {_expert_axis(a, label) for a in anchors}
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
            positions[i] = _owner_slots(a.graph, a.model.labels)
        hits = _match(positions[i][rank, owner], probe["launches"])
        if hits != [tuple(frame.slots[name])]:
            raise ValueError("isolated router does not uniquely match its physical slot")
        ((node, packet),) = hits[0]
        first, last = a.graph["release_slots"][node][packet]
        if first < 0 or first != last or a.graph["launch_kinds"][rank][first] != 2:
            raise ValueError("router is not independently issued")
    signature, volume = probes[0]["launches"][0]
    result = [*label[:4], [signature], *label[5:]]
    return result, [volume], probes[0]["us"], "router_projection"


def _slot(anchors, layout, frames, selected, name, pos, projection, weight, held_out, router):
    row = frames[selected].slots[name]
    index = row.index(pos)
    label_id, _ = anchors[selected].graph["nodes"][pos[0]][1][pos[1]]
    label = anchors[selected].model.labels[label_id]
    if projection is not None:
        signature, volume = projection["launches"][index]
        if label[2] != "compute" or label[5] is not None:
            raise ValueError("projection conflicts with physical owner")
        label = [*label[:4], [signature], *label[5:]]
        if any(len(frame.slots[name]) != len(row) for frame in frames):
            reference = anchors[selected]
            legs = [reference.graph["nodes"][i][1][j] for i, j in row]
            times = [reference.values[pid, tuple(vol)] for pid, vol in legs]
            if sum(times) <= 0:
                raise ValueError("no price for multipacket projection")
            return label, [volume], projection["us"] * times[index] / sum(times), "projection"
    elif any(len(frame.slots[name]) != 1 for frame in frames):
        raise ValueError("unexpected multi-issue packet")
    cells = []
    for a, frame in zip(anchors, frames, strict=True):
        i, j = frame.slots[name][index]
        cells.append(a.graph["nodes"][i][1][j])
    records = [a.model.labels[pid] for a, (pid, _) in zip(anchors, cells, strict=True)]
    bases = [record[:4] + record[5:6] + record[7:] for record in records]
    if any(b != bases[0] for b in bases):
        raise ValueError("owner, fusion, channel or lane changed")
    if projection is not None:
        scale = [volume]
        if any(record[4] != [signature] for record in records[1:5]):
            if len(row) != 1:
                raise ValueError("changed multipacket implementation")
            return label, scale, projection["us"], "projection"
    else:
        if any(record[4] != label[4] for record in records):
            return router(name, label)
        columns = zip(*(coords for _, coords in cells), strict=True)
        scale = [_volume(anchors, layout, label, column) for column in columns]
    if label[5] is not None:
        # Arrival skew changes ranks between observations. Remove it at the
        # rendezvous, before interpolating one joint service time across sizes.
        times = [
            min(a.values[k, tuple(v)] for k, v in a.graph["nodes"][frame.slots[name][index][0]][1])
            for a, frame in zip(anchors, frames, strict=True)
        ]
    else:
        times = [a.values[p, tuple(v)] for a, (p, v) in zip(anchors, cells, strict=True)]
    for side in (2, 3):
        query = (anchors[side].size - anchors[1].size) / (anchors[4].size - anchors[1].size)
        observed = cells[side]
        held_out[side][observed[0], tuple(observed[1])] = _blend(times[1], times[4], query)
    return label, scale, _blend(times[2], times[3], weight), "interpolated"


def _validation(anchors, held_out):
    """Replay two withheld price vectors, holding their topology and releases fixed."""
    rows = []
    for i, values in held_out.items():
        if not values:
            continue
        a = anchors[i]
        fixed = a.model._submission_offsets(a.layout.features, a.graph, "repeated")
        actual = a.model._scheduled_ranks(a.graph, a.values, fixed)
        replay = a.model._scheduled_ranks(a.graph, {**a.values, **values}, fixed)
        if not set(values) <= a.values.keys() or any(x <= 0 for x in actual):
            raise ValueError("Invalid holdout price support.")
        errors = [abs(p / v - 1) for p, v in zip(replay, actual, strict=True)]
        device = a.model._scheduled_ranks(a.graph, a.values, None)
        counterfactual = a.model._scheduled_ranks(a.graph, {**a.values, **values}, None)
        device_errors = [abs(p / v - 1) for p, v in zip(counterfactual, device, strict=True)]
        info = dict(
            max_device_relative=max(device_errors),
            dispatch=a.layout.dispatch,
            repriced=len(values),
            reference_ms=actual,
            interpolated_ms=replay,
            max_relative=max(errors),
        )
        rows.append(info)
    return rows


def _lower(program, layout, anchors):
    size = layout.ranks[0].padded
    weight = (size - anchors[2].size) / (anchors[3].size - anchors[2].size)
    graphs = [a.graph for a in anchors]
    assignments, projections = _projection_map(program, layout, anchors)
    try:
        frames, selected, choices = _align(anchors, assignments, projections, layout)
    except ValueError as exc:
        changed = differing_regions(graphs, [a.model.labels for a in anchors])
        tasks = [request("implementation", rank=r, owner=k) for r, k in changed]
        raise NeedCalibration(
            "launch topology or dependencies changed for " + layout.dispatch,
            tasks or [request("dependency")],
        ) from exc
    assigned = assignments[int(selected >= 3)]
    template = anchors[selected]
    counts = Counter()
    nodes = []
    labels = {}
    prices = {}
    unresolved = {}
    held_out = {2: {}, 3: {}}
    positions = {}

    def router(name, label):
        return _router_projection(program, anchors, layout, frames, positions, name, label)

    for i, (parents, packets) in enumerate(template.graph["nodes"]):
        issued = []
        for j, (original, _) in enumerate(packets):
            name = frames[selected].nodes[i][j]
            projection = projections.get(assigned.get((i, j)))
            try:
                label, scale, us, method = _slot(
                    anchors, layout, frames, selected, name, (i, j), projection, weight, held_out, router
                )
                pid = digest(label)[:24]
            except NeedCalibration as exc:
                unresolved.update((digest(task), task) for task in exc.tasks)
                continue
            except ValueError as exc:
                rank, _, kind, owner, _, _, slot, *_ = template.model.labels[original]
                task = request("implementation", rank=rank, owner=owner, slot=slot, family=kind, reason=str(exc))
                unresolved[digest(task)] = task
                continue
            if not math.isfinite(us) or us < 0 or pid in labels:
                raise ValueError("Invalid or duplicated region price.")
            counts[method] += 1
            labels[pid] = label
            prices[pid] = [[list(axes(label[2], layout.features, label[0])) + scale, us]]
            issued.append([pid, scale])
        nodes.append([parents, issued])
    if unresolved:
        raise NeedCalibration("unresolved physical regions for " + layout.dispatch, list(unresolved.values()))
    graph = dict(template.graph, nodes=nodes)
    validation = _validation(anchors, held_out)
    if any(max(v["max_relative"], v["max_device_relative"]) >= 0.05 for v in validation):
        raise NeedCalibration(
            "Unstable local price interval for " + layout.dispatch,
            [request("price", reason="failed joint price holdout", validation=validation)],
        )
    evidence = dict(
        price_validation=validation,
        withheld=[a.layout.dispatch for a in anchors[2:4]],
        prices=dict(counts),
        mapped_projection_packets=len(assigned),
    )
    return _publish(program, layout, anchors, choices, graph, labels, prices, evidence)


def _publish(program, layout, anchors, choices, graph, labels, prices, evidence):
    size = layout.ranks[0].padded
    coverage = verify_regions(graph, labels, program.program.ranks)
    channels = program.program.channels(layout, graph, labels)
    for anchor in anchors:
        reference = program.program.channels(anchor.layout, anchor.graph, anchor.model.labels)
        for actual, observed in zip(channels, reference, strict=True):
            if (actual["operation"], actual["members"]) != (observed["operation"], observed["members"]):
                raise NeedCalibration("Changed collective sequence.", [request("communication", **actual)])
            if actual["bytes"] * anchor.size != observed["bytes"] * size and actual["bytes"] != observed["bytes"]:
                raise NeedCalibration("Unverified collective payload.", [request("communication", **actual)])
    key = digest(graph)
    bank = dict(
        labels=labels,
        graphs={key: graph},
        variants={layout.dispatch: [[list(layout.features[4:]), key]]},
    )
    submission = _cadence([anchors[i] for i in choices], layout, key)
    evidence.update(
        submission_states=submission["calibration_states"],
        payload_bytes=dict(Counter(str(c["bytes"]) for c in channels)),
        dispatches=[a.layout.dispatch for a in anchors],
        sources=list(dict.fromkeys(a.source for a in anchors)),
        coverage=coverage,
        graph=key,
        launch_support=[anchors[i].layout.dispatch for i in choices],
        expert_policy="empirical" if anchors[0].model.bank.get("experts") else None,
    )
    body = dict(
        domain=program.body["domain"],
        prices=prices,
        bank=bank,
        submission=submission,
        lowering=evidence,
    )
    return WorkloadPrices(dict(schema="workload.prices.v1", body=body, sha256=digest(body)))


def _observed_price(anchor, pid, grid):
    """A second interpolation inside a sparse anchor would hide missing measurements."""
    rank, _, kind = anchor.model.labels[pid][:3]
    coord = axes(kind, anchor.layout.features, rank) + tuple(grid)
    if not any(tuple(x) == coord for x, _ in anchor.model.body["prices"].get(pid, ())):
        raise MissingPrice(
            f"Missing sparse anchor price for {pid}.",
            tasks=[request("operator", rank=rank, family=kind, identity=pid, coordinates=coord)],
        )
    value = anchor.values[pid, tuple(grid)]
    if not math.isfinite(value) or value < 0:
        raise ValueError("Invalid sparse prefill observation.")
    return value


def _approximate(program, layout, anchors):
    """Reuse one entire observed plan, preserving barriers, fused packets and submission edges."""
    near, other = anchors
    if any(a.model.bank.get("experts") for a in anchors) or skeleton(near.graph) != skeleton(other.graph):
        raise ValueError("A sparse prefill needs matching nonrouted dependencies across ranks.")
    size = layout.ranks[0].padded
    ratio = size / near.size
    nodes, labels, prices = [], {}, {}
    for (parents, packets), (_, peers) in zip(near.graph["nodes"], other.graph["nodes"], strict=True):
        cells = []
        for (pid, grid), (peer, alternate) in zip(packets, peers, strict=True):
            label = near.model.labels[pid]
            if pid != peer or label != other.model.labels[peer] or pid in labels:
                raise ValueError("Sparse prefill anchors disagree on implementation or launch ownership.")
            if any((v - w) * (near.size - other.size) < 0 for v, w in zip(grid, alternate, strict=True)):
                raise ValueError("Nonmonotone launch volume across prefill anchors.")
            # Keep fixed grids intact. Varying grids are estimates, not verified tile rules.
            scale = [
                v if v == w else (v * size + near.size - 1) // near.size for v, w in zip(grid, alternate, strict=True)
            ]
            duration = _observed_price(near, pid, grid)
            _observed_price(other, peer, alternate)
            if grid != alternate and label[2] not in ("logits", "comm-logits"):
                duration *= ratio
            cells.append([pid, scale])
            labels[pid] = label
            prices[pid] = [[list(axes(label[2], layout.features, label[0])) + scale, duration]]
        nodes.append([parents, cells])
    graph = dict(near.graph, nodes=nodes)
    if program.projections:
        slots = _owner_slots(graph, labels)
        for (rank, owner, _), shape in program.program.projections(layout).items():
            measured = program.projections.get((rank, shape))
            if measured and not _match(slots[rank, owner], measured["launches"]):
                raise NeedCalibration(
                    "An isolated projection contradicts the sparse prefill implementation.",
                    [request("implementation", rank=rank, owner=owner, shape=shape)],
                )
    evidence = dict(
        approximate=True,
        template=near.layout.dispatch,
        row_ratio=ratio,
        prices=dict(approximate=len(prices)),
        recommendation=request("implementation", reason="verify sparse prefill implementation and prices"),
    )
    return _publish(program, layout, anchors, (0, 1), graph, labels, prices, evidence)


def lower(program, layout, width, *, allow_approximation=False):
    candidates = support(layout, program.descriptors.values())
    approximate = not candidates and allow_approximation
    if approximate:
        candidates = nearby_prefills(layout, program.descriptors.values())
    if not candidates:
        raise NeedCalibration(
            "physical implementation for " + layout.dispatch,
            [request("implementation", reason="no validated rank-local shape interval")],
        )
    anchors = []
    for other in candidates:
        idx = program.choose(program.index[other.signature], width)
        model = program.panels[idx]
        graph, values = model._priced_nodes(other.features)
        anchors.append(Anchor(other, model, graph, values, program.source(idx)))
    return _approximate(program, layout, anchors) if approximate else _lower(program, layout, anchors)
