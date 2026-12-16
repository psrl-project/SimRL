"""Lower parameterized native intervals into SimRL streams and collective dependency edges."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from srl.cost.graph import ExecutionGraph, KernelNode, Phase, Stream

from ...optimizer_offload import OptimizerPlacementCost
from .blocks import ScheduleEntry, validate_collectives
from .ports import ScheduleUnitPorts


@dataclass(frozen=True)
class PriceSlot:
    """Indices in a simultaneous group of per-rank measurements, or an optimizer operation."""

    sources: tuple[tuple[int, int], ...]
    offload: str = ""
    arrivals: tuple[tuple[int, str], ...] = ()


@dataclass(frozen=True)
class ScheduleUnit:
    """A local execution graph with reusable price slots and observable stream exits."""

    graph: ExecutionGraph
    slots: tuple[PriceSlot | None, ...]
    ends: tuple[str, ...]

    @cached_property
    def ports(self):
        return ScheduleUnitPorts(self.graph, self.ends)

    def prices(self, lines: list[list[dict]], shards: list[dict]) -> np.ndarray:
        """Remove rendezvous waiting before replaying dependencies in the simulator."""

        def quote(slot):
            if slot is None:
                return 0.0
            if slot.offload:
                r, _ = slot.sources[0]
                return shards[r][slot.offload]
            return min(lines[r][i]["us"] for r, i in slot.sources) * 1e-6

        values = np.asarray([quote(slot) for slot in self.slots])
        if np.any(values < 0) or not np.isfinite(values).all():
            raise ValueError("A native interval has an invalid duration.")
        return values


def _fx_owners(desc, tag, phase):
    if tag["layer"] < 0:
        return ()
    layer = desc["layers"][tag["layer"]]
    part = tag["op"].removesuffix("_grad")
    target = layer["attention"] if part in ("attention", "core_attn") else layer["mlp"]
    owners = [target]
    for scope, phases in desc.get("compiler", {}).items():
        router = part == "mlp" and "experts" in layer and scope.endswith((".gating", ".routing"))
        if router or scope.startswith(target + "."):
            owner = "forward" if phase == Phase.RECOMPUTE else phase.value
            owners.extend(f"{scope}/{owner}/{key}" for key in phases.get(owner, []))
            if owner == "backward":
                owners.extend(f"{scope}/native_backward/{key}" for key in phases.get("native_backward", []))
    return tuple(dict.fromkeys(owners))


def lower_unit(unit_phase: str, lines: list[list[dict]], ranks: list[dict]) -> ScheduleUnit:
    """Preserve rank issue order. Only a blocking collective joins the participating streams."""
    joins = validate_collectives(lines, symbolic=True)
    names = {}
    arrivals = defaultdict(dict)
    submissions = {}
    consumed = set()
    nodes = []
    slots = []
    ends = []
    for j, ((members, _), peers) in enumerate(joins.items()):
        mapping = submissions if peers[members[0]][1]["asynchronous"] else names
        for r, (i, _) in peers.items():
            mapping[r, i] = f"join/{j}"
    for r, (line, desc) in enumerate(zip(lines, ranks, strict=True)):
        previous = ()
        stream = Stream("compute", r)
        groups = []
        for i, tag in enumerate(line):
            slot = PriceSlot(((r, i),))
            phase = Phase.RECOMPUTE if tag.get("replay") else Phase(unit_phase)
            if (r, i) in names:
                join = names[r, i]
                if not previous:
                    raise ValueError("Communication lacks a local arrival boundary.")
                arrivals[join][r] = previous[0]
                previous = (join,)
                continue
            family = tag["op"]
            if "wait" in tag:
                delta, origin = tag["wait"]
                if delta or (r, origin) not in submissions or origin >= i or (r, origin) in consumed:
                    raise ValueError("Work completion has no matching asynchronous submission in this interval.")
                consumed.add((r, origin))
                previous = (*previous, submissions[r, origin])
                family = "wait_" + line[origin]["collective"]["op"]
            elif "collective" in tag:
                family = "submit_" + tag["collective"]["op"]
            elif family.startswith("offload/"):
                g = int(family.split("/")[1])
                if g != len(groups):
                    raise ValueError("Native optimizer shards do not follow their initialization order.")
                groups.append(g)
                placement = desc["placement"][g]
                price_keys = {f"0/{x}/{b}" for b in range(len(placement["buckets"])) for x in ("d2h", "cpu", "h2d")}
                if placement["gpu_params"]:
                    price_keys.add("0/gpu/0")
                part = OptimizerPlacementCost([placement], dict.fromkeys(price_keys, 1.0))
                parent = f"r{r}/{i}/"
                subgraph = part.lower(r, ())
                for child in subgraph:
                    price = child.name.split("/optimizer/")[-1]
                    ready = child.family == "weights_ready"
                    item = None if ready else PriceSlot(slot.sources, f"{g}/" + price.split("/", 1)[1])
                    nodes.append(
                        replace(
                            child,
                            name=parent + child.name,
                            duration_s=0.0 if ready else None,
                            query=item,
                            depends_on=tuple(parent + k for k in child.depends_on) or previous,
                        )
                    )
                    slots.append(item)
                previous = (nodes[-1].name,)
                continue
            node = KernelNode(
                f"r{r}/{i}/{tag['layer']}/{family}",
                stream,
                phase,
                family=family,
                depends_on=previous,
                query=slot,
                origins=_fx_owners(desc, tag, phase),
            )
            if (r, i) in submissions:
                arrivals[submissions[r, i]][r] = node.name
            nodes.append(node)
            slots.append(slot)
            previous = (node.name,)
        if unit_phase == "optimizer" and len(groups) != len(desc["placement"]):
            raise ValueError("A native optimizer group is absent from the execution graph.")
        ends.append(previous[0])
    if consumed != submissions.keys():
        raise ValueError("A native asynchronous submission has no completion edge.")
    for j, ((members, _), peers) in enumerate(joins.items()):
        first = members[0]
        i, call = peers[first]
        # A nonblocking call contributes submission and exposed wait, with no redundant service charge.
        async_issue = call["asynchronous"]
        participants = arrivals[f"join/{j}"]
        ready = tuple((r, participants[r]) for r in members)
        slot = None if async_issue else PriceSlot(tuple((r, peers[r][0]) for r in members), arrivals=ready)
        tag = lines[first][i]
        phase = Phase.RECOMPUTE if tag.get("replay") else Phase(unit_phase)
        stream = Stream("collective/" + ",".join(map(str, members)), first)
        refs = tuple(dict.fromkeys(participants.values()))
        nodes.append(
            KernelNode(
                f"join/{j}",
                stream,
                phase,
                family=("issued_" if async_issue else "") + call["op"],
                duration_s=0.0 if async_issue else None,
                query=slot,
                depends_on=refs,
                origins=(f"torch.distributed.{call['op']}",),
            )
        )
        slots.append(slot)
    return ScheduleUnit(ExecutionGraph(tuple(nodes)), tuple(slots), tuple(ends))


def assemble(entries: tuple[ScheduleEntry, ...], units: dict[str, ScheduleUnit]):
    """Compose the scheduled units. A microbatch can advance once its own rank is ready."""
    nodes = []
    previous = ()
    endpoints = []
    for j, block in enumerate(entries):
        unit = units[block.unit]
        prefix = f"{j}/{block.unit}/"
        for node in unit.graph.nodes:
            inputs = tuple(prefix + k for k in node.depends_on)
            if not inputs and previous:
                inputs = (previous[node.stream.index],)
            nodes.append(replace(node, name=prefix + node.name, depends_on=inputs))
        previous = tuple(prefix + k for k in unit.ends)
        endpoints.append(previous)
    return ExecutionGraph(tuple(nodes)), endpoints


def assemble_pipeline(entries, units, plan):
    """Permute aligned price columns into physical stream order and join both peers exactly once."""
    from .pipeline import Exchange

    columns = {}
    by_rank = defaultdict(list)
    ends = []
    for j, block in enumerate(entries):
        unit = units[block.unit]
        prefix = f"{j}/{block.unit}/"
        for node in unit.graph.nodes:
            columns[prefix + node.name] = len(columns)
            by_rank[j, node.stream.index].append(node)
        ends.append(tuple(prefix + key for key in unit.ends))
    for op in plan.exchanges:
        for r in op.members:
            columns[f"{op.name}/r{r}"] = len(columns)
        columns[op.name] = len(columns)

    issued = []
    input_clocks = [[None for _ in plan.orders] for _ in entries]
    arrivals = defaultdict(dict)
    for r in range(len(plan.orders)):
        previous = ()
        for action in plan.sequence(r):
            if isinstance(action, Exchange):
                # A stage's very first receive follows zeroing and precedes the local input envelope.
                after = r == action.right and action.forward == 0
                name = f"{action.name}/r{r}"
                issued.append(
                    KernelNode(
                        name,
                        Stream("compute", r),
                        Phase.SYNC,
                        family="pp_boundary",
                        depends_on=(action.name,) if after else previous,
                        query=action,
                    )
                )
                arrivals[action][r] = previous[0] if after else name
                previous = (name if after else action.name,)
                continue
            j = plan.positions[action]
            prefix = f"{j}/{entries[j].unit}/"
            input_clocks[j][r] = previous[0] if previous else None
            for node in by_rank[j, r]:
                parents = tuple(prefix + k for k in node.depends_on) or previous
                issued.append(replace(node, name=prefix + node.name, depends_on=parents))
            previous = (ends[j][r],)
    for op in plan.exchanges:
        issued.append(
            KernelNode(
                op.name,
                Stream(f"pipeline/{op.left}/{op.right}", op.left),
                Phase.SYNC,
                family=op.family,
                depends_on=tuple(arrivals[op][r] for r in op.members),
                query=op,
                origins=("megatron.core.pipeline_parallel.p2p_communication.P2PCommunicator",),
            )
        )
    graph = ExecutionGraph(tuple(issued))
    permutation = [columns[n.name] for n in graph.nodes]
    if len(permutation) != len(columns):
        raise ValueError("The pipeline schedule did not consume all price columns.")
    return graph, ends, input_clocks, permutation
