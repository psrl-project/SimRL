"""prime-rl preset."""

from __future__ import annotations

from dataclasses import dataclass

from srl.policy.prime_rl import PrimeRLPolicy


@dataclass
class PrimeRLPolicyConfig:
    """Dispatch-lag admission and a publish-time staleness sweep."""

    name: str = "prime_rl"
    max_off_policy_steps: int = 8
    max_inflight: int = 1024
    min_inflight: int = 1
    target_lag: int = 1
    action: str = "replace"

    def build(self, max_inflight: int | None = None) -> PrimeRLPolicy:
        policy = PrimeRLPolicy(
            max_off_policy_steps=self.max_off_policy_steps,
            max_inflight=self.max_inflight,
            min_inflight=self.min_inflight,
            target_lag=self.target_lag,
            action=self.action,
        )
        policy.name = self.name
        return policy

    @property
    def horizon(self) -> int:
        return self.max_off_policy_steps

    def ingress_window_groups(
        self,
        batch_size: int,
        group_size: int = 1,
        n_instances: int = 1,
    ) -> int:
        lag_bound = (self.target_lag + 1) * batch_size
        staleness_bound = (self.max_off_policy_steps + 2) * batch_size
        return min(self.max_inflight, max(lag_bound, staleness_bound))
