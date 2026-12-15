"""Read calibration evidence and derive the immutable native schedule from module activity."""

from __future__ import annotations

from pathlib import Path

from srl.cost.graph.evidence import digest, read
from srl.cost.graph.semantic.bind import exact_div
from srl.cost.graph.semantic.compiler_fx import import_compiler_graph

from .blocks import validate_collectives, validate_inventory, validate_record
from .layout import StepLayout
from .pipeline.capture import align_pipeline
from .width import singleton_signature


def check_optimizer_host(rank: dict, host: dict | None) -> None:
    """Require the same CPU allocation and NUMA topology for every offloaded shard."""
    if (
        not isinstance(host, dict)
        or not rank["placement"]
        or not host.get("affinity")
        or host.get("threads", 0) < 1
        or host.get("local_world_size", 0) < 1
        or host.get("gpu_numa", -1) < 0
        or not all(host.get(k) for k in ("cpu_model", "cpu_nodes", "memory_nodes", "memory_policy", "gpu_uuid"))
        or sorted(c for group in host["cpu_nodes"].values() for c in group) != host["affinity"]
        or any(v.get("host") != host or v["threads"] != host["threads"] for v in rank["placement"])
    ):
        raise ValueError("Optimizer host placement differs from the training inventory.")


def check_environment(folder: Path, ranks: list[dict]) -> None:
    """Reject mismatched independent observations before pricing, including partial sidecar inventories."""
    paths = list(folder.glob("program-environment-*.json"))
    if len(paths) != len(ranks):
        raise ValueError("Incomplete training calibration environment inventory.")
    for r, desc in enumerate(ranks):
        row = read(folder / f"program-environment-{r}.json")
        if any(row[k] != desc[k] for k in ("deployment", "device", "cuda", "torch_version", "rank")):
            raise ValueError("Different training deployment, hardware or runtime in independent calibration.")
        if desc["deployment"].get("pp", 1) > 1 and row.get("pipeline_device") != desc["mesh"]["pipeline_device"]:
            raise ValueError("The placement of a pipeline participant changed during calibration.")
        if desc["placement"]:
            check_optimizer_host(desc, row.get("optimizer_host"))


def inventory(folder: Path, compiler: Path | None = None) -> list[dict]:
    """Bind FX origins to initialized native layers without using compiler-run timings."""
    ranks = [read(folder / f"inventory-{i}.json") for i in range(len(list(folder.glob("inventory-*.json"))))]
    if not ranks:
        raise ValueError("Missing native inventories.")
    validate_inventory(ranks, ranks[0]["deployment"])
    if any(folder.glob("program-environment-*.json")):
        check_environment(folder, ranks)
    if compiler is None:
        return ranks
    check_environment(compiler, ranks)
    for r, desc in enumerate(ranks):
        capture = read(compiler / f"capture-{r}.json")
        if any(desc[k] != capture[k] for k in ("rank", "layers", "mesh")):
            raise ValueError("Compiler and native scopes have different owners.")
        origins = {}
        semantics = {}
        singleton_fx = {}
        for module, phases in capture["compiler"].items():
            origins[module] = {}
            for name, graphs in phases.items():
                keys = []
                for rows in graphs:
                    import_compiler_graph(rows)
                    # Keep the dependency and mutation graph. Shapes in this compiler run
                    # are examples, not the target workload's tensor dimensions.
                    ops = [{k: x[k] for k in ("name", "op", "target", "inputs", "writes")} for x in rows]
                    key = digest(ops)
                    semantics[key] = ops
                    cfg = desc["deployment"]
                    if cfg["packing"] == "bshd":
                        signature = singleton_signature(rows, name, cfg["micro_batch_size"])
                        if singleton_fx.setdefault(key, signature) != signature:
                            singleton_fx[key] = None
                    keys.append(key)
                origins[module][name] = sorted(set(keys))
        if not origins or not any("forward" in values for values in origins.values()):
            raise ValueError("Compiler provenance has no forward owner.")
        if not any(set(p) & {"native_backward", "backward"} for p in origins.values()):
            raise ValueError("Compiler provenance has no backward owner.")
        desc["compiler"] = origins
        desc["compiler_graphs"] = semantics
        if singleton_fx:
            desc["singleton_fx"] = singleton_fx
    return ranks


def steps(folder: Path, ranks: list[dict]):
    """Pair every recorded microbatch with its simultaneous ranks."""
    cfg = ranks[0]["deployment"]
    replicas = validate_inventory(ranks, cfg)
    files = list(folder.glob("rank-*-step-*.json.gz"))
    if not files or len(files) % len(ranks):
        raise ValueError("Incomplete native observations.")
    for j in range(len(files) // len(ranks)):
        batch = [read(folder / f"rank-{r}-step-{j}.json.gz") for r in range(len(ranks))]
        layout = StepLayout.bind([row["layout"] for row in batch], cfg, replicas)
        if layout.count != cfg["num_microbatches"]:
            raise ValueError("The native schedule length differs from its deployment.")
        align_pipeline(batch, ranks, layout)
        for row, rank in zip(batch, ranks, strict=True):
            validate_record(row, rank, layout)
        yield layout, batch


def _assign_exchanges(lines, calls, batch, ranks, micro):
    """Infer dispatch and return from native split conservation, including routing weights."""
    # Identify the layer and direction before comparing payloads. Different layers
    # can issue identical or symmetric exchanges, even when routing is perfectly balanced.
    splits = {}
    for r, line in enumerate(lines):
        for ordinal, tag in enumerate(line):
            if tag["op"] in ("experts", "experts_grad") and not ({"collective", "wait"} & tag.keys()):
                key = (r, tag["layer"], bool(tag.get("replay")))
                splits.setdefault(key, ordinal)
    matrices = {}
    for root, desc in enumerate(ranks):
        members = tuple(desc["mesh"]["ep"])
        if root != members[0] or len(members) == 1:
            continue
        for key in batch[root]["routes"][micro]:
            i = int(key)
            matrix = tuple(
                tuple(
                    sum(batch[src]["routes"][micro][key][e] for e in ranks[dst]["layers"][i]["experts"])
                    for dst in members
                )
                for src in members
            )
            matrices[members, i, "dispatch"] = matrix
            matrices[members, i, "return"] = tuple(zip(*matrix))
    seen = set()
    for (members, _), peers in calls.items():
        if peers[members[0]][1]["op"] != "all_to_all_single":
            continue
        if list(members) != ranks[members[0]]["mesh"]["ep"] or micro < 0:
            raise ValueError("Expert communication has an unexpected group or phase.")
        owners = set()
        for r, (ordinal, call) in peers.items():
            mark = lines[r][ordinal]
            i = mark["layer"]
            cut = splits.get((r, i, bool(mark.get("replay"))))
            if cut is None:
                raise ValueError("Expert communication lacks a matching local expert module.")
            flow = "dispatch" if ordinal < cut else "return"
            owners.add((members, i, flow))
        if len(owners) != 1:
            raise ValueError("Ranks disagree on the expert layer or message direction.")
        key = owners.pop()
        if tuple(tuple(peers[r][1]["send"]) for r in members) != matrices.get(key):
            raise ValueError("Expert traffic differs from the recorded router assignments.")
        seen.add(key)
        for r, (ordinal, call) in peers.items():
            lines[r][ordinal]["collective"] = dict(call, flow=key[2], layer=key[1])
    if seen != matrices.keys():
        raise ValueError("Missing expert dispatch or return.")


def normalize(block, batch, ranks, j):
    """Separate launch topology from prices and runtime tensor axes."""
    lines = [row["windows"][j]["chunks"] for row in batch]
    calls = validate_collectives(lines)
    if block.variable:
        _assign_exchanges(lines, calls, batch, ranks, block.index)
    template, shapes = [], {}
    for r, line in enumerate(lines):
        tags = []
        for i, observed in enumerate(line):
            tag = {k: v for k, v in observed.items() if k != "us"}
            if "collective" in observed:
                call = dict(observed["collective"])
                shape = call.pop("shape")
                if call.get("flow"):
                    sent = call.pop("send")
                    call.pop("recv")
                    if not shape or sum(sent) != shape[0]:
                        raise ValueError("An expert message differs from its split sizes.")
                    shape[0] = "routed"
                shapes[f"{r}/{i}"] = shape
                tag["collective"] = call
            tags.append(tag)
        template.append(tags)
    return lines, template, shapes


def axis_rules(observations):
    """Allow a changing dimension only if the capture proves its exact relation to token rows."""
    first, _ = observations[0]
    rules = {}
    for key, shape in first.items():
        r = int(key.split("/")[0])
        if any(len(shapes[key]) != len(shape) for shapes, _ in observations):
            raise ValueError("Collective tensor ranks changed across shapes.")
        dims = []
        for i, value in enumerate(shape):
            if all(shapes[key][i] == value for shapes, _ in observations):
                dims.append(value)
                continue
            from fractions import Fraction

            factors = {Fraction(shapes[key][i], geometry[r][0]) for shapes, geometry in observations if geometry}
            if len(factors) != 1 or not all(geo for _, geo in observations):
                raise ValueError(f"Collective axis {key!r} has no proven physical shape rule.")
            factor = factors.pop()
            dims.append([factor.numerator, factor.denominator])
        rules[key] = dims
    return rules


def shapes_for(rules, geometry):
    """Materialize only integral tensor extents, preserving dynamic routed axes."""
    result = {}
    for key, ruleset in rules.items():
        r = int(key.split("/")[0])
        dims = []
        for dimension in ruleset:
            if isinstance(dimension, list):
                dimension = exact_div(geometry[r][0] * dimension[0], dimension[1])
            dims.append(dimension)
        result[key] = dims
    return result
