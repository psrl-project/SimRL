"""Declare per-rank FX regions and their public ports before reading any device activities."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from graphlib import TopologicalSorter


@dataclass(frozen=True)
class Region:
    """The semantic owner of a set of private implementations."""

    family: str
    parents: tuple[str, ...]
    collectives: tuple[str, ...]
    experts: tuple[str, ...]

    @classmethod
    def from_fx(cls, info):
        reads_kv = any(kind == "kv" for _, reads, _ in info.get("states", ()) for _, kind in reads)
        ops = [op.rsplit("::", 1)[-1].rsplit(".", 1)[-1].lower() for _, op in info.get("operators", ())]
        attention = reads_kv or any("attention" in op for op in ops)
        channels = tuple(op.replace("_", "") for op in ops if op in ("all_reduce", "all_gather", "reduce_scatter"))
        return cls(
            "attention" if attention else "compute",
            tuple(info.get("parents", ())),
            channels,
            tuple(info.get("expert_modules", ())),
        )


class RankSemantics:
    """Compile the tensor, state and communication contract once for a worker."""

    def __init__(self, definitions):
        self.regions = {owner: Region.from_fx(info) for owner, info in definitions.items()}
        parents = {name: region.parents for name, region in self.regions.items()}
        self.order = tuple(TopologicalSorter(parents).static_order())
        if len(self.order) != len(parents):
            raise ValueError("Unknown FX dependency in worker program.")

    def family(self, owner, collective):
        if owner.startswith("runner/"):
            if owner == "runner/graph_output_copy":
                return "compute"
            return "comm-logits" if collective else "logits"
        if owner not in self.regions:
            raise ValueError(f"Missing FX semantics for {owner!r}.")
        return "comm" if collective else self.regions[owner].family

    def experts(self, owner):
        return self.regions[owner].experts if owner in self.regions else ()

    def bind(self, packets):
        """Connect FX edges at region boundaries, forwarding dependencies through views."""
        sites = defaultdict(list)
        for i, packet in enumerate(packets):
            sites[packet["owner"]].append(i)
        outputs = {}
        for owner in self.order:
            region = self.regions[owner]
            incoming = {i for parent in region.parents for i in outputs[parent]}
            indices = sites[owner]
            members = set(indices)
            leaves = members.copy()
            calls = []
            for i in indices:
                packet = packets[i]
                internal = members.intersection(packet["parents"])
                if not internal:
                    if any(parent >= i for parent in incoming):
                        raise ValueError("Physical execution disagrees with the compiler dependency.")
                    packet["parents"] = sorted(incoming.union(packet["parents"]))
                leaves.difference_update(internal)
                if packet["channel"]:
                    op = packet["channel"][2].split("/")[0].replace("_", "")
                    if op not in {"dispatch", "combine"}:
                        calls.append(op)
            if tuple(calls) != region.collectives:
                raise ValueError(f"Unmatched FX collective slots for {owner!r}: {region.collectives} vs {calls}.")
            outputs[owner] = leaves or incoming
        return packets


@dataclass(frozen=True)
class Port:
    """A public resource plus a private position used only to check continuity."""

    resource: tuple
    ordinal: int | None

    @classmethod
    def from_label(cls, label):
        lane, ordinal = label[6] if len(label) > 6 else (None, None)
        channel = label[5] if len(label) > 5 else None
        group = None if not channel else (tuple(channel[0]), channel[1].split("/")[0].replace("_", ""))
        return cls((*label[:4], lane, group, *label[7:]), ordinal)

    def precedes(self, other):
        return self.resource == other.resource and self.ordinal is not None and self.ordinal + 1 == other.ordinal
