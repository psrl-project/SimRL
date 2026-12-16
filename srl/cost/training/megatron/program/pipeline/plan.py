"""Build Megatron's noninterleaved training schedule from the physical pipeline groups."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..blocks import ScheduleEntry, schedule


@dataclass(frozen=True)
class Exchange:
    """A blocking transfer or a duplex transaction with two independent microbatch IDs."""

    left: int
    right: int
    forward: int | None
    backward: int | None

    @property
    def members(self) -> tuple[int, int]:
        return self.left, self.right

    @property
    def family(self) -> str:
        if self.forward is None:
            return "pp_backward"
        return "pp_forward" if self.backward is None else "pp_duplex"

    @property
    def name(self) -> str:
        return f"pipeline/{self.left}/{self.right}/f{self.forward}/b{self.backward}"


def issue_order(group: tuple[int, ...], stage: int, count: int) -> tuple[ScheduleEntry | Exchange, ...]:
    """Schedule named unit calls and adjacent stage rendezvous."""
    if not 0 <= stage < len(group) or count < 1:
        raise ValueError("Invalid pipeline stage or accumulation count.")
    warmup = min(len(group) - stage - 1, count)
    active = count - warmup
    calls = {(b.phase, b.index): b for b in schedule(count) if b.variable}
    actions = []

    def transfer(edge, forward=None, backward=None):
        if 0 <= edge < len(group) - 1:
            actions.append(Exchange(group[edge], group[edge + 1], forward, backward))

    for i in range(warmup):
        transfer(stage - 1, forward=i)
        actions.append(calls["forward", i])
        transfer(stage, forward=i)
    if active:
        transfer(stage - 1, forward=warmup)
    for i in range(active):
        actions.append(calls["forward", warmup + i])
        transfer(stage, forward=warmup + i, backward=i)
        actions.append(calls["backward", i])
        transfer(stage - 1, forward=warmup + i + 1 if i + 1 < active else None, backward=i)
    for i in range(active, count):
        transfer(stage, backward=i)
        actions.append(calls["backward", i])
        transfer(stage - 1, backward=i)
    return tuple(actions)


class Pipeline:
    """Connect every forward activation and backward gradient to exactly one peer."""

    def __init__(self, ranks, count):
        self.stages = tuple(r["mesh"]["stage"] for r in ranks)
        self.entries = schedule(count)
        self.positions = {block: j for j, block in enumerate(self.entries)}
        self.after = {b: self.entries[i + 1] for b, i in self.positions.items() if b.variable}
        orders = []
        pairs = defaultdict(list)
        for rank, desc in enumerate(ranks):
            actions = issue_order(tuple(desc["mesh"]["pp"]), self.stages[rank], count)
            orders.append(actions)
            for op in actions:
                if isinstance(op, Exchange):
                    pairs[op].append(rank)
        for op, peers in pairs.items():
            if sorted(op.members) != peers:
                raise ValueError(f"Unmatched pipeline communication at {op.name}.")
        self.orders = tuple(orders)
        self.exchanges = tuple(pairs)
        self.count = count

    def sequence(self, rank):
        """Place the initial sync before receiving input and gradient finalization after the last send."""
        yield self.entries[0]
        previous = None
        for op in self.orders[rank]:
            if isinstance(op, ScheduleEntry):
                if previous is not None:
                    yield self.after[previous]
                previous = op
            yield op
        yield self.after[previous]
        yield from self.entries[-2:]
