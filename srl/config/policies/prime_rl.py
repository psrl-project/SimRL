"""prime-rl preset."""

from __future__ import annotations

from dataclasses import dataclass

from srl.policy.prime_rl import PrimeRLPolicy


@dataclass
class PrimeRLPolicyConfig:
    """Dispatch-lag admission, a KV-seeded concurrency ramp, and a staleness sweep.

    `max_inflight`, `min_inflight` and `initial_inflight` are episode counts,
    matching real prime-rl's `ConcurrencyConfig`. When `initial_inflight` is
    unset, the policy seeds the cap from the fleet's KV capacity divided by
    the longest context, then grows it per pool turnover.
    """

    name: str = "prime_rl"
    max_off_policy_steps: int = 8
    max_inflight: int = 1024
    min_inflight: int = 1
    initial_inflight: int | None = None
    target_lag: int = 1
    action: str = "replace"

    def build(self, max_inflight: int | None = None) -> PrimeRLPolicy:
        policy = PrimeRLPolicy(
            max_off_policy_steps=self.max_off_policy_steps,
            max_inflight=self.max_inflight,
            min_inflight=self.min_inflight,
            initial_inflight=self.initial_inflight,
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
        max_groups = max(1, self.max_inflight // max(1, group_size))
        lag_bound = (self.target_lag + 1) * batch_size
        staleness_bound = (self.max_off_policy_steps + 2) * batch_size
        return min(max_groups, max(lag_bound, staleness_bound))
