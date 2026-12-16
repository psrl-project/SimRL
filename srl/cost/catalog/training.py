"""Persist Megatron units once, keeping simultaneous rank prices in their original order."""

from __future__ import annotations

from dataclasses import asdict

from srl.cost.graph import ExecutionGraph, KernelNode, Phase, Stream
from srl.cost.graph.evidence import digest
from srl.cost.training.megatron.program.library import TrainingLibrary, deployment_identity
from srl.cost.training.megatron.program.lower import PriceSlot, ScheduleUnit
from srl.cost.training.megatron.program.runtime import TrainingProgram

from .store import partition


def _store_unit(store, unit):
    ports = unit.ports
    for n, slot in zip(unit.graph.nodes, unit.slots, strict=True):
        if (
            n.query != slot
            or n.duration_s != (0 if slot is None else None)
            or (n.multiplier, n.scale, n.kernels, n.surcharge_s) != (1, 1, 1, 0)
        ):
            raise ValueError(f"Unrepresentable training operator {n.name}.")
    binding = dict(
        columns=[i for i, *_ in ports.instructions],
        slots=[asdict(slot) if slot else None for slot in unit.slots],
    )
    return dict(
        order=store.put("fragments", ports.order.record()),
        binding=store.put("implementations", binding),
    )


def _restore_unit(store, entry):
    order = store.order(entry["order"])
    binding = store.get("implementations", entry["binding"])
    columns = binding["columns"]
    if sorted(columns) != list(range(len(order.parents))) or len(columns) != len(binding["slots"]):
        raise ValueError("Training price slots must match the stored execution order.")
    slots = tuple(
        PriceSlot(tuple(map(tuple, s["sources"])), s["offload"], tuple(map(tuple, s["arrivals"]))) if s else None
        for s in binding["slots"]
    )
    nodes = [None] * len(columns)
    names = [row[4] for row in order.resources]
    for j, col in enumerate(columns):
        kind, rank, phase, family, name, origins = order.resources[j]
        nodes[col] = KernelNode(
            name,
            Stream(kind, rank),
            Phase(phase),
            family=family,
            origins=origins,
            query=slots[col],
            duration_s=None if slots[col] else 0.0,
            depends_on=tuple(names[p] for p in order.parents[j]),
        )
    unit = ScheduleUnit(ExecutionGraph(tuple(nodes)), slots, tuple(names[e] for (e,) in order.exits))
    if unit.ports.order.identity != order.identity:
        raise ValueError("Training resource or dependency contract changed on load.")
    return unit


def dump(store, programs):
    library = TrainingLibrary(programs)
    reference = library.reference
    cfg = reference.config
    records = []
    for p in library.programs:
        pricing, skeleton = partition(p.data, {"samples", "prices", "visits", "route_prior", "width_sources"})
        if "pipeline" in skeleton:
            samples, skeleton["pipeline"] = partition(skeleton["pipeline"], {"samples"})
            pricing["pipeline"] = samples
        records.append(
            dict(
                digest=digest(p.data),
                topology=p.topology,
                width=p.config["micro_batch_size"],
                count=p.config["num_microbatches"],
                units={key: _store_unit(store, unit) for key, unit in p.units.items()},
                rules=store.put("implementations", skeleton),
                prices=store.put("prices", pricing),
            )
        )
    return dict(
        kind="training",
        deployment=deployment_identity(reference),
        model=digest([cfg["checkpoint"], reference.ranks[0]["model"]]),
        precision=cfg.get("precision"),
        window="training_step",
        mesh={axis: cfg.get(axis, 1) for axis in ("tp", "pp", "dp", "ep", "cp")},
        partition=[len(r["layers"]) for r in reference.ranks],
        policy={k: cfg.get(k) for k in ("packing", "recompute", "optimizer", "seq_length")},
        records=records,
    )


def load(store, manifest, cache):
    programs = []
    for item in manifest["records"]:
        if "units" not in item:
            raise ValueError("Rebuild the training catalog from current training programs.")
        data = store.get("implementations", item["rules"])
        prices = store.get("prices", item["prices"])
        if "pipeline" in prices:
            data["pipeline"].update(prices.pop("pipeline"))
        data.update(prices)
        if digest(data) != item["digest"]:
            raise ValueError("The stored training prices and rules belong to different snapshots.")
        units = {}
        for key, entry in item["units"].items():
            pair = entry["order"], entry["binding"]
            if pair not in cache:
                cache[pair] = _restore_unit(store, entry)
            units[key] = cache[pair]
        program = TrainingProgram(data, units=units)
        if program.topology != item["topology"] or deployment_identity(program) != manifest["deployment"]:
            raise ValueError("The stored training units disagree with the deployment.")
        programs.append(program)
    return TrainingLibrary(programs)
