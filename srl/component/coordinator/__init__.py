"""Who holds which GPUs, and how a resource changes between awake and asleep.

The training side and the rollout fleet are tenants of one GPU budget. A
`ResourceTable` says which GPUs each tenant claims while it is awake, so overlap
between them is a set query rather than a placement mode: disjoint claims are
disaggregated, fully overlapping ones are colocated, and a partial overlap is
hybrid. A `Transition` names what a change of the awake set would do, before
anything mutates.
"""

from __future__ import annotations

from .coordinator import Coordinator, CoordinatorEvent
from .cost import LifecycleCost
from .lifecycle import Lifecycle, Transition
from .table import Claim, ResourceId, ResourceTable, Role

__all__ = [
    "Claim",
    "Coordinator",
    "CoordinatorEvent",
    "Lifecycle",
    "LifecycleCost",
    "ResourceId",
    "ResourceTable",
    "Role",
    "Transition",
]
