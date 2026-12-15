"""External execution contracts, independent of launch identifiers and prices."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .evidence import digest


class OperatorKind(str, Enum):
    COMPUTE = "compute"
    COLLECTIVE = "collective"
    TRANSFER = "transfer"
    HOST = "host"
    SYNC = "sync"


@dataclass(frozen=True)
class OperatorGraph:
    """Intern the observable order, resources and exits of an execution fragment."""

    identity: str
    parents: tuple[tuple[int, ...], ...]
    exits: tuple[tuple[int, ...], ...]
    kinds: tuple[OperatorKind, ...]
    resources: tuple
    submissions: tuple

    @classmethod
    def build(cls, parents, exits, kinds, resources, submissions=()):
        parents = tuple(tuple(p) for p in parents)
        exits = tuple(tuple(row) for row in exits)
        n = len(parents)
        if not n or len(kinds) != n or len(resources) != n:
            raise ValueError("Every execution slot needs a resource and an operator kind.")
        if any(any(not 0 <= p < i for p in row) for i, row in enumerate(parents)):
            raise ValueError("Operator inputs must precede their users.")
        if not exits or any(not row or any(not 0 <= e < n for e in row) for row in exits):
            raise ValueError("Missing or out of range operator exit.")
        identity = digest(("operator.v1", parents, exits, kinds, resources, submissions))
        return cls(identity, parents, exits, tuple(kinds), tuple(resources), tuple(submissions))

    @classmethod
    def restore(cls, record):
        """Check all references before admitting a portable order to a graph library."""

        def freeze(value):
            return tuple(map(freeze, value)) if isinstance(value, list) else value

        return cls.build(
            record["parents"],
            record["exits"],
            tuple(OperatorKind(k) for k in record["kinds"]),
            freeze(record["resources"]),
            freeze(record["submissions"]),
        )

    def finish_times(self, prices):
        """Consume one (service, earliest completion) pair per slot in order, in the caller's units."""
        clocks = []
        for parents, (service, earliest) in zip(self.parents, prices, strict=True):
            ready = clocks[parents[0]] if len(parents) == 1 else max((clocks[p] for p in parents), default=0.0)
            clocks.append(max(earliest, ready + service))
        return [max(clocks[i] for i in row) for row in self.exits]

    def record(self):
        """A portable graph, with no execution clocks or mutable simulator state."""
        return dict(
            parents=self.parents,
            exits=self.exits,
            kinds=self.kinds,
            resources=self.resources,
            submissions=self.submissions,
        )


@dataclass(frozen=True)
class OperatorTime:
    """Service and earliest possible completion in a single clock domain."""

    service: float
    earliest: float

    def finish(self, ready):
        return max(self.earliest, ready + self.service)
