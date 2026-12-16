"""Moving pods between the rollout fleet and training, at committed points.

- `ElasticState` and `ElasticPlanner` (`planner.py`) decide whether a new `Assignment`
  should be installed, and which tenants serve once it is.
- `Simulator` runs the phases: sleep what holds the changing pods, wait for those sleeps,
  install, then wake the serving set. One handover is in flight at a time.

Wired into `Simulator` via `SimConfig.elastic`, disabled by default.
"""

from __future__ import annotations

from .planner import (
    ElasticConfig,
    ElasticPlan,
    ElasticPlanner,
    ElasticState,
    ElasticTPPlanner,
    NoElasticPlanner,
    build_elastic_planner,
)

__all__ = [
    "ElasticConfig",
    "ElasticPlan",
    "ElasticPlanner",
    "ElasticState",
    "ElasticTPPlanner",
    "NoElasticPlanner",
    "build_elastic_planner",
]
