"""What one sleep or wake costs, per role.

Each scalar prices one real operation the simulator does not model: putting a
rollout engine to sleep, waking a training worker, and so on. They are
calibrated from the real system rather than fitted from a simulated span,
because inside a colocated step only two sums are observable, so the four
cannot be separated from each other by any simulator output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .table import RoleKind


@dataclass(frozen=True)
class LifecycleCost:
    """Seconds charged to each role's sleep and wake transitions."""

    rollout_sleep_s: float = 0.0
    rollout_wake_s: float = 0.0
    training_sleep_s: float = 0.0
    training_wake_s: float = 0.0

    def __post_init__(self) -> None:
        for name in ("rollout_sleep_s", "rollout_wake_s", "training_sleep_s", "training_wake_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number, got {value!r}.")

    def sleep_s(self, kind: RoleKind) -> float:
        """Seconds a tenant of `kind` spends in `Lifecycle.SLEEPING`."""
        return self.rollout_sleep_s if kind is RoleKind.ROLLOUT else self.training_sleep_s

    def wake_s(self, kind: RoleKind) -> float:
        """Seconds a tenant of `kind` spends in `Lifecycle.WAKING`, before any weight load."""
        return self.rollout_wake_s if kind is RoleKind.ROLLOUT else self.training_wake_s
