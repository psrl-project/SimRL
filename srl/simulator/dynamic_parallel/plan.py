"""The shape a dynamic-parallel run is allowed to take.

The slot catalogue itself is a `ResourceTable` (`srl/component/coordinator/table.py`), the same
one every other placement decision reads. This module holds only the declarative knobs that say
which TP degrees are in play and who decides when to switch between them.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DynamicParallelConfig:
    """A dynamic-parallel run's fixed shape: every TP degree in play, the GPU budget, and the
    planner that decides when to reshape. Lives on `SimConfig.dynamic_parallel`.

    The per-degree cost models are not here: they go through `Simulator`'s own `rollout_costs`
    constructor argument, the same way the single-TP path already takes its one `rollout_cost`
    outside `SimConfig` (a config dataclass holds declarative shape, not runtime cost objects).
    """

    tp_degrees: tuple[int, ...]
    n_gpus: int
    kv_blocks_per_tp: dict[int, int]
    """TP degree -> KV capacity in blocks while a slot of that degree is awake. Sized by the
    caller for whatever memory model the run assumes (e.g. sleep mode freeing an asleep slot's
    share back to the pool, so an awake slot gets the full `gpu_memory_utilization` budget for
    its own degree)."""
    planner: str = "resident_threshold"
    planner_args: dict = field(default_factory=dict)
    initial_tp: int | None = None
    """Homogeneous degree every slot starts awake at. None uses the smallest configured degree."""

    def __post_init__(self) -> None:
        if not self.tp_degrees:
            raise ValueError("dynamic_parallel needs at least one TP degree.")
        missing_kv = sorted(set(self.tp_degrees) - set(self.kv_blocks_per_tp))
        if missing_kv:
            raise ValueError(f"tp_degrees {self.tp_degrees} has no kv_blocks_per_tp entry for {missing_kv}.")
