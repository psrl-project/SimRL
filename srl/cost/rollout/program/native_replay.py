"""Bind observed replay activities to the dependency DAG supplied by the CUDA driver."""

from collections import defaultdict
from graphlib import TopologicalSorter


def bind_replay(manifest, events, enclosing, collectives=None):
    from .compiler_window import demangle, device_signature, driver_copy

    def key(sig):
        if sig[0] != "kernel":
            return (sig[0],)
        return sig[0], demangle(sig[1]), tuple(sig[2]), tuple(sig[3])

    nodes = manifest["nodes"]
    parents = {}
    successors = defaultdict(list)
    remaining = {}
    ready = defaultdict(set)
    order = TopologicalSorter({i: n["parents"] for i, n in enumerate(nodes)}).static_order()
    for i in order:
        node = nodes[i]
        # Contract CUDA event and empty nodes while preserving all producing branches.
        ancestors = set()
        for p in node["parents"]:
            ancestors.update([p] if nodes[p]["signature"] else parents[p])
        parents[i] = ancestors
        if node["signature"]:
            remaining[i] = len(ancestors)
            for p in ancestors:
                successors[p].append(i)
            if not ancestors:
                ready[key(node["signature"])].add(i)
    owners, edges, observed = {}, {}, {}
    event_ends = {}
    for index, event in events:
        sig = key(device_signature(event["cat"], event["name"], event["args"]))
        choices = set(ready[sig])
        if driver_copy(event):
            # The CUDA driver can lower a captured device copy to its copy kernel.
            choices.update(ready[("gpu_memcpy",)])
        if len(choices) > 1 and "ts" in event:
            # Only a full-completion edge can exclude an overlapping producer.
            choices = {
                i
                for i in choices
                if all(
                    p in {edge[0] for edge in nodes[i].get("programmatic", ())}
                    or event_ends.get(p, float("-inf")) <= event["ts"]
                    for p in parents[i]
                )
            }
        if len(choices) > 1:
            # Swapping symmetric siblings cannot change attribution or any edge.
            roles = {
                (
                    enclosing or nodes[i]["owner"],
                    nodes[i].get("collective"),
                    frozenset(parents[i]),
                    tuple(sorted(successors[i])),
                    tuple(tuple(e) for e in nodes[i].get("programmatic", ())),
                )
                for i in choices
            }
            if len(roles) == 1:
                choices = {min(choices)}
        if len(choices) != 1:
            raise ValueError(f"Native replay has {len(choices)} ready nodes matching {event['name'][:120]}.")
        i = choices.pop()
        ready[key(nodes[i]["signature"])].remove(i)
        if "ts" in event:
            event_ends[i] = event["ts"] + event["dur"]
        owner = enclosing or nodes[i]["owner"]
        if owner is None:
            if nodes[i]["signature"][0] == "gpu_memcpy" and (
                (event["cat"] == "gpu_memcpy" and "DtoD" in event["name"]) or driver_copy(event)
            ):
                owner = "runner/graph_output_copy"
            else:
                raise ValueError(f"Unowned native device activity {event['name'][:120]}.")
        if collectives is not None and nodes[i].get("collective"):
            collectives[index] = nodes[i]["collective"]
        owners[index] = owner
        edges[index] = {observed[p] for p in parents[i]}
        observed[i] = index
        for child in successors[i]:
            remaining[child] -= 1
            if remaining[child] == 0:
                ready[key(nodes[child]["signature"])].add(child)
    if len(observed) != len(remaining):
        raise ValueError("Native replay omitted captured device nodes.")
    return owners, edges
