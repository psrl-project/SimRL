"""Map compiler regions to rank-local launches and verify routed exchanges."""

from __future__ import annotations

from collections import Counter, defaultdict

from srl.cost.graph.evidence import digest, read
from srl.cost.graph.semantic.compiler_fx import import_compiler_graph, program_identity
from srl.cost.graph.semantic.fx_shapes import region_interface, token_dimension


def structures(root, ranks, *, workers=None):
    definitions = {}
    for r in ranks:
        graphs = read(root / f"fx-rank{r}.json")
        if not graphs or any(not g.get("pieces") for g in graphs):
            raise ValueError(f"Missing compiler partitions on rank {r}.")
        if workers is not None and digest(program_identity(graphs)) != workers[r]["fx"]:
            raise ValueError(f"Compiler graph for rank {r} changed since calibration.")
        result = {}
        for i, graph in enumerate(graphs):
            axis = token_dimension(graph["nodes"]) if workers is not None else None
            import_compiler_graph(graph["nodes"])
            stitch = import_compiler_graph(graph["stitch"])
            modules = [n for n in graph["stitch"] if n["op"] == "call_module"]
            calls = {n["target"]: n["name"] for n in modules}
            if len(calls) != len(modules) or set(calls) != set(graph["pieces"]):
                raise ValueError("Compiler partition inventory disagrees with the stitching graph.")
            deps = stitch.data_dependencies()

            def upstream(name):
                if name in calls.values():
                    return {name}
                return {u for d in deps.get(name, ()) for u in upstream(d)}

            names = {v: f"fx/{i}/{k}" for k, v in calls.items()}
            for k, rows in graph["pieces"].items():
                piece = import_compiler_graph(rows)
                parents = {names[u] for dep in deps[calls[k]] for u in upstream(dep)}
                expert_modules = {
                    n["module"][-1]
                    for n in rows
                    if n["module"] and n["target"].rsplit(".", 1)[-1].split("::")[-1] == "moe_forward"
                }
                if len(expert_modules) > 1:
                    raise ValueError("An expert partition needs distinct routing call sites.")
                interfaces = {n["name"] for n in rows if n["op"] in ("placeholder", "output")}
                result[names[calls[k]]] = dict(
                    parents=sorted(parents),
                    expert_modules=sorted(expert_modules),
                    tensor_edges=piece.data_dependencies(),
                    state_edges=piece.state_dependencies(),
                    operators=[(op.name, op.family) for op in piece.ops if op.name not in interfaces],
                    states=[
                        (
                            op.name,
                            [(v.layer, v.kind) for v in op.state_reads],
                            [(v.layer, v.kind) for v in op.state_writes],
                        )
                        for op in piece.ops
                        if op.state_reads or op.state_writes
                    ],
                )
                if axis is not None:
                    result[names[calls[k]]]["interface"] = region_interface(rows, axis)
            # Persistent state is identified by layer across compiler partitions.
            last_writer = {}
            for target in (names[node] for node in calls.values()):
                info = result[target]
                for _, reads, writes in info["states"]:
                    for layer, kind in reads:
                        prior = last_writer.get((layer, kind))
                        if prior is not None and prior != target:
                            info["parents"] = sorted(set(info["parents"]) | {prior})
                    for layer, kind in writes:
                        if kind in ("recurrent", "conv", "kv"):
                            last_writer[layer, kind] = target
        definitions[r] = result
    return definitions


def rank_plan(rows, groups, definitions, *, ep_backend=None):
    """Charge one device interval union per PDL pair. Keep all other device activities individually visible."""
    packets = []
    original = {}
    tail = {}
    collective_idx = Counter()
    region_nodes = defaultdict(list)
    i = 0
    while i < len(rows):
        row = rows[i]
        block = [row]
        start = i
        if "twoshotallreduce" in str(row["signature"][1]).lower():
            if (
                i + 1 >= len(rows)
                or "rmsnormlamport" not in str(rows[i + 1]["signature"][1]).lower()
                or rows[i + 1]["lane"] != row["lane"]
                or rows[i + 1]["owner"] != row["owner"]
            ):
                raise ValueError("Unmatched two-shot reduction or normalization.")
            block.append(rows[i + 1])
            i += 1
        owner = row["owner"]
        if owner.startswith("fx/") and owner not in definitions:
            raise ValueError(f"Unknown compiler partition {owner!r}.")
        lane = row["lane"]
        dependencies = {p for item in block for p in item["parents"]}
        if any(p < 0 or p > i for p in dependencies):
            raise ValueError("Noncausal CUDA stream dependency.")
        parents = {original[p] for p in dependencies if p < start}
        if lane in tail:
            parents.add(tail[lane])
        k = len(packets)
        for idx in range(start, i + 1):
            original[idx] = k
        comm = row["comm"]
        channel = None
        if comm:
            # In TP/EP layouts with equal membership both names refer to the same rendezvous.
            observed = row.get("group_call")
            if observed:
                _, _, group, collective = observed.split("/")
                members = tuple(map(int, group.split(",")))
                if members not in map(tuple, groups.values()):
                    raise ValueError("Unknown process group on a collective launch.")
                if ep_backend == "allgather_reducescatter" and definitions.get(owner, {}).get("expert_modules"):
                    collective = {
                        "all_gatherv": "dispatch",
                        "dispatch_router_logits": "dispatch",
                        "reduce_scatterv": "combine",
                    }.get(collective, collective)
                comm = collective + "/" + comm
            elif ep_backend == "allgather_reducescatter" and definitions.get(owner, {}).get("expert_modules"):
                # The AG/RS manager gathers inputs before expert work and scatters
                # outputs after it. Unequal chunks may use broadcast/reduce.
                multis = {tuple(v) for v in groups.values() if len(v) > 1}
                if len(multis) != 1 or comm not in ("allgather", "broadcast", "reducescatter", "reduce"):
                    raise ValueError(f"Ambiguous backend or group for expert collective {comm!r}.")
                (members,) = multis
                comm = ("dispatch/" if comm in ("allgather", "broadcast") else "combine/") + comm
            elif len(groups["tp"]) > 1:
                members = tuple(groups["tp"])
            else:
                raise ValueError(f"Unknown group for collective {comm!r}.")
            if len(members) > 1:
                channel = [list(members), collective_idx[members], comm]
                collective_idx[members] += 1
        end = max(x["start"] + x["duration"] for x in block)
        last = -float("inf")
        busy = 0.0
        for x in block:
            busy += max(0.0, x["start"] + x["duration"] - max(last, x["start"]))
            last = max(last, x["start"] + x["duration"])
        packets.append(
            dict(
                owner=owner,
                lane=lane,
                channel=channel,
                expert=row.get("expert", False),
                parents=sorted(parents),
                signatures=[x["signature"] for x in block],
                launches=[x["launch"] for x in block if "launch" in x],
                start=row["start"],
                end=end,
                busy=busy,
            )
        )
        region_nodes[owner].append(k)
        tail[lane] = k
        i += 1

    roots, leaves = {}, {}
    for region, indices in region_nodes.items():
        members = set(indices)
        internal = {idx: members.intersection(packets[idx]["parents"]) for idx in indices}
        roots[region] = [idx for idx in indices if not internal[idx]]
        leaves[region] = members.difference(*internal.values())

    # View-only compiler partitions may sit between two regions that actually launch kernels.
    def terminal_regions(region, visited):
        if region in visited:
            raise ValueError("Cyclic compiler partition graph.")
        if region in leaves:
            return leaves[region]
        return {
            idx for parent in definitions[region]["parents"] for idx in terminal_regions(parent, visited | {region})
        }

    for region, meta in definitions.items():
        sources = {idx for parent in meta["parents"] for idx in terminal_regions(parent, set())}
        for first in roots.get(region, ()):
            if any(idx >= first for idx in sources):
                raise ValueError("Physical execution disagrees with the compiler dependency.")
            packets[first]["parents"] = sorted(sources.union(packets[first]["parents"]))
    return packets


def verify_routing(routes, paths, *, partitioned=True):
    if not routes:
        return {}
    layer_set = set(next(iter(routes.values())))
    if (
        set(routes) != set(map(str, paths))
        or not layer_set
        or any(set(layers) != layer_set for layers in routes.values())
    ):
        raise ValueError("Incomplete expert ranks or layer inventory.")
    traffic = {}
    for layer in next(iter(routes.values())):
        experts = next(iter(routes.values()))[layer]
        n = len(experts["counts"])
        owners = {}
        for r, per_layer in routes.items():
            row = per_layer[layer]
            if (
                len(row["counts"]) != n
                or row["top_k"] != experts["top_k"]
                or any(type(v) is not int or not 0 <= v <= row["tokens"] for v in row["counts"])
                or sum(row["counts"]) != row["top_k"] * row["tokens"]
            ):
                raise ValueError("Invalid expert assignment histogram.")
            if not partitioned and set(row["local"]) != set(range(n)):
                raise ValueError("Tensor-sharded experts require the complete local expert ID set.")
            for expert in per_layer[layer]["local"]:
                if partitioned and expert in owners:
                    raise ValueError("Duplicate expert placement.")
                owners[expert] = int(r)
        if set(owners) != set(range(n)):
            raise ValueError("Incomplete expert placement.")
        # TP participants share input tokens. DP replicas own distinct tokens.
        sources = {}
        for r, path in paths.items():
            value = routes[str(r)][layer]
            if path in sources and sources[path] != value["counts"]:
                raise ValueError("Replicated token routes disagree within a TP group.")
            sources[path] = value["counts"]
        if not partitioned:
            traffic[layer] = dict(
                assignments=sum(sum(v) for v in sources.values()),
                local={r: sum(info[layer]["counts"]) for r, info in routes.items()},
            )
            continue
        local = {
            r: sum(counts[e] for counts in sources.values() for e in info[layer]["local"])
            for r, info in routes.items()
        }
        tokens = sum(sum(counts) for counts in sources.values())
        if sum(local.values()) != tokens:
            raise ValueError("Expert dispatch lost assignments.")
        traffic[layer] = dict(
            assignments=tokens,
            local=local,
            assignments_by_replica={
                p.name: [sum(counts[e] for e in routes[r][layer]["local"]) for r in sorted(routes, key=int)]
                for p, counts in sources.items()
            },
        )
    return traffic
