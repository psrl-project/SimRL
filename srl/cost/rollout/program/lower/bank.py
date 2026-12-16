"""Compile calibration observations into mode graphs and independent operator price rows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

from srl.cost.graph.evidence import digest
from srl.cost.graph.operators import OperatorGraph

from ..operator_prices import PriceBinding
from .ranks import bind_ranks, link, register
from .topology import ScheduleTemplates


@dataclass(frozen=True)
class LaunchBinding:
    """One shared expansion of operator slots for pricing and physical diagnostics."""

    key: str
    mode: str
    plan: PriceBinding
    metadata: dict

    @cached_property
    def positions(self):
        """Map packet indices to their containing operator and position, without storing edges."""
        slots = [None] * sum(map(len, self.plan.groups))
        for slot, group in enumerate(self.plan.groups):
            for offset, i in enumerate(group):
                slots[i] = (slot, offset)
        return slots

    def parents(self, i):
        slot, offset = self.positions[i]
        if offset:
            return [self.plan.groups[slot][offset - 1]]
        return sorted(self.plan.groups[p][-1] for p in self.plan.order.parents[slot])

    @cached_property
    def ends(self):
        return [sorted(self.plan.groups[p][-1] for p in row) for row in self.plan.order.exits]


class _Packets(Sequence):
    """Expose diagnostic packet dependencies on demand from the shared operator order."""

    def __init__(self, binding, cells):
        self.binding = binding
        self.cells = cells

    def __len__(self):
        return len(self.cells)

    def __getitem__(self, i):
        return self.binding.parents(i), self.cells[i]


class PriceRow(dict):
    """An operator price vector with a view of its shared launch metadata."""

    def __init__(self, key, binding, cells):
        self.key = key
        self.binding = binding
        self.cells = cells
        if len(cells) != len(binding.positions):
            raise ValueError("The binding must price every physical packet exactly once.")
        super().__init__(binding.metadata, nodes=_Packets(binding, cells), ends=binding.ends)

    def reprice(self, cells, dispatch):
        return PriceRow(digest((self.key, dispatch, cells)), self.binding, cells)


class BankBuilder:
    """Consume each capture once. Only externally visible dependencies survive as graphs."""

    def __init__(self):
        self.registry = ScheduleTemplates()
        self.bindings = {}
        self.rows = {}

    def add(self, key, graph, labels):
        if key in self.rows:
            return
        plan = self.registry.resolve(graph, labels)
        cells = [entries for _, entries in graph["nodes"]]
        modes, groups = bind_ranks(self.registry, plan)
        mode = modes[0] if len(set(modes)) == 1 else "MULTIPLE"
        metadata = {k: v for k, v in graph.items() if k not in ("nodes", "ends")}
        recipe = dict(mode=mode, modes=modes, groups=groups, releases=plan.releases, metadata=metadata)
        binding = digest(recipe)
        self.bindings.setdefault(binding, recipe)
        self.rows[key] = [binding, cells]

    def record(self, **evidence):
        graphs = {
            mode: {str(rank): fragment.record() for rank, fragment in ranks.items()}
            for mode, ranks in self.registry.modes.items()
        }
        return dict(evidence, graphs=graphs, bindings=self.bindings, rows=self.rows)


def load_orders(registry, graphs, *, stored=None, sealed=False):
    fragments = []
    for mode, ranks in graphs.items():
        for rank, record in ranks.items():
            if sealed and int(rank) not in registry.modes.get(mode, {}):
                raise ValueError("A structural witness cannot extend the deployment graph library.")
            fragment = stored[mode, rank] if stored is not None else OperatorGraph.restore(record)
            fragments.append((mode, int(rank), fragment))
    register(registry, fragments)


def load_rows(registry, bank):
    """Resolve one price binding per implementation, independently of the number of shapes."""
    bindings = {}
    for key, recipe in bank["bindings"].items():
        if digest(recipe) != key:
            raise ValueError("Launch binding does not match its identity.")
        modes = tuple(recipe["modes"])
        if not modes or recipe["mode"] != (modes[0] if len(set(modes)) == 1 else "MULTIPLE"):
            raise ValueError("Invalid dispatch mode for the participating ranks.")
        if key not in registry.bindings:
            order, _ = link(registry, modes)
            groups = tuple(map(tuple, recipe["groups"]))
            count = sum(map(len, groups))
            if (
                len(groups) != len(order.parents)
                or not all(groups)
                or sorted(i for group in groups for i in group) != list(range(count))
            ):
                raise ValueError("Incomplete operator binding.")
            releases = recipe["releases"]
            if releases is not None:
                releases = tuple(tuple(map(tuple, row)) for row in releases)
            registry.bindings[key] = PriceBinding(order, groups, releases)
        bindings[key] = LaunchBinding(key, recipe["mode"], registry.bindings[key], recipe["metadata"])
    rows = {key: PriceRow(key, bindings[recipe], cells) for key, (recipe, cells) in bank["rows"].items()}
    for dispatch, variants in bank.get("variants", {}).items():
        mode = dispatch.split("/", 1)[0]
        local = dispatch.partition("@")[2]
        ranks = tuple(row.split(",", 1)[0] for row in local.split("+")) if local else ()
        for _, key in variants:
            if key not in rows or rows[key].binding.mode != mode:
                raise ValueError("The price row does not match the dispatch mode.")
            if ranks and tuple(bank["bindings"][rows[key].binding.key]["modes"]) != ranks:
                raise ValueError("The price row does not match the rank dispatch modes.")
    return rows
