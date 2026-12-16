"""Dynamic heterogeneous parallelism for the rollout fleet.

- The slot catalogue is a `ResourceTable` (`srl/component/coordinator/table.py`): each claim
  reserves a GPU-disjoint window and never changes degree.
- `SlotFleet` (`fleet.py`) owns one instance per slot for the whole run and reshapes which
  GPU-disjoint subset is awake, mid-round, at a completion event -- not only at a weight update.
  The awake set itself belongs to the `Coordinator`, so a reshape is a transition like any other.
- `ReshapePlanner` / `ResidentThresholdPlanner` (`planner.py`) decide the target awake set from
  the fleet's current occupancy.

Wired into `Simulator` via `SimConfig.dynamic_parallel` (`native` backend only).
"""

from __future__ import annotations

from .fleet import SlotFleet
from .plan import DynamicParallelConfig
from .planner import ReshapePlanner, ReshapeState, ResidentThresholdPlanner, build_reshape_planner

__all__ = [
    "DynamicParallelConfig",
    "ReshapePlanner",
    "ReshapeState",
    "ResidentThresholdPlanner",
    "SlotFleet",
    "build_reshape_planner",
]
