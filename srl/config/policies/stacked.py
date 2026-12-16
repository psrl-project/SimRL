"""Stacked policy preset: one budget for L1, L2 and L3, with the two upper layers switchable."""

from __future__ import annotations

from dataclasses import dataclass

from srl.policy.stacked import StackedPolicy


@dataclass
class StackedPolicyConfig:
    """AReaL admission plus optional ROLL runtime cancel and verl-v1 training filter."""

    name: str = "stacked"
    budget: int = 8
    l2: bool = True
    l3: bool = True
    pause_mode: str = "abort"

    def build(self, max_inflight: int | None = None) -> StackedPolicy:
        policy = StackedPolicy(
            budget=self.budget,
            l2=self.l2,
            l3=self.l3,
            pause_mode=self.pause_mode,
            max_inflight=max_inflight,
        )
        policy.name = self.name
        return policy

    @property
    def horizon(self) -> int:
        return self.budget

    def ingress_window_groups(
        self,
        batch_size: int,
        group_size: int = 1,
        n_instances: int = 1,
    ) -> int:
        # Same startup footprint as AReaL's preset: L1 is the same bucket.
        return (2 * self.budget + 1) * batch_size
