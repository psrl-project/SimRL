"""An ordered, cycling sequence of groups shared by both workload shapes.

DAPO samples N responses per prompt, so a group is the unit the simulator admits and
consumes together. Both workload shapes differ only in what one response carries: a
single-turn response is an output length, an agentic response is a trajectory plan.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Generic, TypeVar

G = TypeVar("G")
P = TypeVar("P")


class GroupedSequence(Generic[G, P]):
    """An ordered, cycling sequence of groups.

    A group exposes `group_id`, `prompt_len`, and a tuple of payloads named by
    `payload_attr`. Every group must carry the same number of payloads. Indices
    beyond the sequence wrap around, and because the sequence is group-ordered and
    complete, wraparound restarts on a group boundary.
    """

    def __init__(
        self,
        groups: Sequence[G],
        *,
        payload_attr: str,
        unit_noun: str,
        owner_label: str,
    ) -> None:
        if not groups:
            raise ValueError(f"{owner_label} needs at least one group.")
        self.groups: list[G] = list(groups)
        self.group_size = len(getattr(self.groups[0], payload_attr))
        if self.group_size == 0:
            raise ValueError(
                f"Every group must hold the same number of {unit_noun}, expected "
                f"{self.group_size}."
            )
        for group in self.groups:
            size = len(getattr(group, payload_attr))
            if size != self.group_size:
                raise ValueError(
                    f"Every group must hold the same number of {unit_noun}, expected "
                    f"{self.group_size}, got {size}."
                )
        self._requests: list[tuple[int, int, P]] = [
            (group.group_id, group.prompt_len, payload)
            for group in self.groups
            for payload in getattr(group, payload_attr)
        ]

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def n_requests(self) -> int:
        return len(self._requests)

    @property
    def mean_prompt_len(self) -> float:
        """Mean prompt length per request, so larger groups weigh more."""
        return sum(prompt_len for _, prompt_len, _ in self._requests) / len(self._requests)

    def request(self, index: int) -> tuple[int, int, P]:
        """Return `(group_id, prompt_len, payload)` for an index, wrapping."""
        return self._requests[index % len(self._requests)]
