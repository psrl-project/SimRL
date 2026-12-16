"""Match physical launch slots and construct their per-rank dependency graph."""

import math
from collections import Counter, defaultdict
from graphlib import TopologicalSorter

from srl.cost.graph.evidence import digest

from ..replica_steps import logit_rows, price_dispatch, rank_features, rank_offsets
from ..routing import bind_layer
from ..submission import rank_binding
from .semantics import RankSemantics

LOGIT_KINDS = ("logits", "comm-logits")


def axes(kind, x, rank=0):
    """Keep the exact dispatch prefix ahead of the numeric interpolation axes."""
    local = rank_features(x, rank)
    dispatch = price_dispatch(local)
    if kind in LOGIT_KINDS:
        dispatch += (logit_rows(local),)
    if kind in ("comm", "comm-logits"):
        return dispatch + tuple(x[i + 2] for i in rank_offsets(x))
    if kind == "attention":
        return dispatch + local[4:7]
    return dispatch


def _implementation(packet, semantics):
    owner = packet["owner"]
    # Keep the launch variant (including block shape), group and rank. Grid size
    # varies with tensor volume and belongs on a pricing axis.
    signatures = [[s[0], s[1], list(s[3]) if s[0] == "kernel" else None] for s in packet["signatures"]]
    kind = semantics.family(owner, packet["channel"])
    channel = packet["channel"]
    return kind, [owner, signatures, channel and [list(channel[0]), channel[2]]]


def implementation(packet, definitions):
    return _implementation(packet, RankSemantics(definitions))


def implementation_contract(graph, labels):
    """Ignore only the tiling of a named Triton launch at the same bound FX slot."""

    def signature(pid, scale):
        label = labels[pid]
        if len(label) < 7 or not label[3].startswith("fx/") or label[5] is not None:
            return pid, scale
        launches = []
        for (kind, name, block), volume in zip(label[4], scale, strict=True):
            if kind == "kernel" and name.startswith("triton_"):
                launches.append([kind, name])
            else:
                launches.append([kind, name, block, volume])
        return [*label[:4], launches, *label[5:]]

    nodes = [
        [parents, [signature(pid, scale) for pid, scale in prices]]
        for parents, prices in graph["nodes"]
    ]
    return digest(dict(graph, nodes=nodes))


def physical_graph(x, plans, defs, *, pricing=True, bind_slots=True, routes=None):
    nodes = {}
    observations = defaultdict(list)
    labels = {}
    ends = []
    geometry = {}
    launch_kinds = []
    release_slots = {}
    for r, plan in enumerate(plans):
        semantics = defs[r] if isinstance(defs[r], RankSemantics) else RankSemantics(defs[r])
        slots = Counter()
        names = [f"r{r}/{i}" if p["channel"] is None else "c/" + str(p["channel"]) for i, p in enumerate(plan)]
        kinds, rank_slots = rank_binding(plan)
        launch_kinds.append(kinds)
        release_slots.update({(r, name): slot for name, slot in zip(names, rank_slots, strict=True)})
        ends.append(set(names) - {names[j] for p in plan for j in p["parents"]})
        for i, p in enumerate(plan):
            key = names[i]
            kind, impl = _implementation(p, semantics)
            label = [r, rank_features(x,r)[0], kind, *impl]
            if bind_slots:
                # The same CUDA binary can serve different projections inside
                # one FX partition. Preserve their identities across input sizes.
                slot = (p["owner"], p["lane"])
                label.append([p["lane"], slots[slot]])
                slots[slot] += 1
            if routes:
                label.append(bind_layer(p, semantics.experts(p["owner"]), routes[str(r)]))
            price = digest(label)[:24]
            labels[price] = label
            scale = tuple(math.prod(sig[2]) if sig[0] == "kernel" else int(sig[2]) for sig in p["signatures"])
            geometry[r, key] = list(scale)
            if pricing:
                # Kineto increases host submission gaps. Only FULL replay-internal
                # gaps have a device-side origin independent of host instrumentation.
                gap = 0.0
                if rank_features(x,r)[0] == "FULL" and p["owner"].startswith("fx/") and p["parents"]:
                    gap = max(0, p["start"] - max(plan[j]["end"] for j in p["parents"]))
                observations[price, scale].append(p["busy"] + gap)
            node = nodes.setdefault(key, dict(parents=set(), prices=[], members=p["channel"] and p["channel"][0]))
            node["parents"].update(names[j] for j in p["parents"])
            node["prices"].append(price)
    for n in nodes.values():
        if n["members"] and sorted(labels[k][0] for k in n["prices"]) != sorted(n["members"]):
            raise ValueError("Incomplete collective participants.")
    order = list(TopologicalSorter({name: sorted(n["parents"]) for name, n in nodes.items()}).static_order())
    index = {name: i for i, name in enumerate(order)}
    graph = dict(
        nodes=[
            [
                sorted(index[p] for p in nodes[name]["parents"]),
                [[pid, geometry[labels[pid][0], name]] for pid in nodes[name]["prices"]],
            ]
            for name in order
        ],
        ends=[sorted(index[name] for name in names) for names in ends],
    )
    if routes and rank_offsets(x):
        transfers = {}
        seen = defaultdict(set)
        for name, node in nodes.items():
            if not node["members"]:
                continue
            quotes = [labels[k] for k in node["prices"]]
            operation = quotes[0][5][1]
            semantic, _, implementation_name = operation.partition("/")
            if semantic not in {"dispatch", "combine"}:
                continue
            layers = {v[-1] for v in quotes}
            if len(layers) != 1 or None in layers:
                raise ValueError("EP partners disagree on the routed layer for a transfer.")
            (layer,) = layers
            seen[layer].add(semantic)
            transfers[str(index[name])] = dict(
                layer=layer, stage=semantic, members=node["members"], implementation=implementation_name
            )
        if any(seen[layer] != {"dispatch", "combine"} for layer in next(iter(routes.values()))):
            raise ValueError("Incomplete dispatch/combine coverage for a distributed expert layer.")
        graph["expert_transfers"] = transfers
    graph["launch_kinds"] = launch_kinds
    graph["release_slots"] = [
        [release_slots[labels[pid][0], name] for pid in nodes[name]["prices"]] for name in order
    ]
    return graph, labels, observations
