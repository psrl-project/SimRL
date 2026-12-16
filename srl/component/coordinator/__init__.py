"""Who may claim which resources, and which roles are awake right now.

The training side and the rollout fleet are roles of one resource budget. A `ResourceTable`
states what the hardware allows, and a frozen `Assignment` is the catalogue of every role that
could ever be awake and the resources it may claim, so overlap between claims is a set query
rather than a placement mode: disjoint claims are disaggregated, fully overlapping ones are
colocated, and a partial overlap is hybrid. A `Placement` is the one cut awake now,
resource-disjoint by construction, and a `Transition` names what a change of it would do
before anything mutates.
"""

from __future__ import annotations

from .assignment import Assignment, slot_degrees_assignment, static_assignment, validate_assignment
from .coordinator import Coordinator, CoordinatorEvent
from .cost import LifecycleCost
from .lifecycle import Lifecycle, Transition
from .placement import Placement, PlacementDiff
from .table import Resource, ResourceTable, Role, RoleKind

__all__ = [
    "Assignment",
    "Coordinator",
    "CoordinatorEvent",
    "Lifecycle",
    "LifecycleCost",
    "Placement",
    "PlacementDiff",
    "Resource",
    "ResourceTable",
    "Role",
    "RoleKind",
    "Transition",
    "slot_degrees_assignment",
    "static_assignment",
    "validate_assignment",
]
