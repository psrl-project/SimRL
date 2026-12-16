"""Training runs at the width its catalogue role declares, and every step is priced at it.

The catalogue is frozen, so the width does not change mid-run: a multi-width deployment
declares several training roles and picks one, which the placement unit tests cover. These
tests cover the single-role case the config builds.
"""

from __future__ import annotations

import pytest

from srl.component.coordinator import Role, RoleKind
from srl.cost.rollout import UnifiedRoofline
from srl.cost.training import FixedTrainingMemory, TrainingCostModel
from srl.cost.training.base import (
    TrainingLatencyModel,
    TrainingMemoryModel,
    TrainingParallelism,
    TrainingWorkload,
)
from srl.policy.verl_v1 import VerlV1Policy
from srl.simulator import SimConfig, Simulator
from srl.telemetry.store import JsonlStore
from srl.workload.distributions import uniform
from srl.workload.grouped import GroupedWorkload

pytestmark = pytest.mark.core

COST = UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7)

TRAINING = Role(RoleKind.TRAINING, 0)


class _RecordingLatency(TrainingLatencyModel):
    """Prices every step at one second and remembers the world size it was asked about."""

    def __init__(self) -> None:
        self.world_sizes: list[int] = []

    def predict(self, workload: TrainingWorkload, parallelism: TrainingParallelism) -> float:
        self.world_sizes.append(parallelism.world_size)
        return 1.0


class _WidthMemory(TrainingMemoryModel):
    """Peak memory that grows with the world size, so each width has its own peak."""

    def __init__(self, per_rank_bytes: int) -> None:
        self.per_rank_bytes = per_rank_bytes

    def predict(self, workload: TrainingWorkload, parallelism: TrainingParallelism) -> int:
        return self.per_rank_bytes * parallelism.world_size


def _sim(
    recorder: _RecordingLatency,
    store: JsonlStore | None = None,
    n_versions: int = 3,
    memory: TrainingMemoryModel | None = None,
    capacity: int | None = None,
) -> Simulator:
    """Four TP1 rollout instances on resources 0 to 3 and training at DP2 on resources 4 and 5."""
    return Simulator(
        rollout_cost=COST,
        training_cost=TrainingCostModel(recorder, memory or FixedTrainingMemory(0)),
        policy=VerlV1Policy(num_warmup_batches=2.0),
        cfg=SimConfig(
            batch_size=4,
            n_versions=n_versions,
            n_instances=4,
            training_dp=2,
            training_gpu_memory_bytes=capacity,
            workload=GroupedWorkload.from_lengths([128], uniform(64, 40, 200, seed=3)),
        ),
        store=store,
        backend="native",
    )


def test_the_width_training_runs_at_is_the_catalogue_roles():
    sim = _sim(_RecordingLatency())
    assert sim.training_role == TRAINING
    assert sim.training_parallelism == TrainingParallelism(dp=2)
    assert sim.coordinator.assignment.parallelism_of[TRAINING] == TrainingParallelism(dp=2)


def test_every_step_is_priced_at_the_catalogue_width():
    recorder = _RecordingLatency()
    sim = _sim(recorder)
    sim._train_cycle((100, 120, 90, 110))
    sim._train_cycle((100, 120, 90, 110))
    assert recorder.world_sizes == [2, 2]


def test_a_run_prices_and_reports_every_step_at_the_catalogue_width(tmp_path):
    recorder = _RecordingLatency()
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    sim = _sim(recorder, store=store)
    result = sim.run()
    store.close()

    assert not result.livelocked
    assert recorder.world_sizes and set(recorder.world_sizes) == {2}
    rows = list(JsonlStore(tmp_path / "logs").iter("train"))
    assert rows and {row["training_dp"] for row in rows} == {2}


def test_the_capacity_check_prices_a_step_at_the_catalogue_width():
    """Peak memory is DP2's, so a capacity between the two widths' peaks refuses the run."""
    fits = _sim(_RecordingLatency(), n_versions=1, memory=_WidthMemory(1000), capacity=3000)
    assert not fits.run().livelocked

    tight = _sim(_RecordingLatency(), n_versions=1, memory=_WidthMemory(2000), capacity=3000)
    with pytest.raises(RuntimeError, match="exceeds configured capacity"):
        tight.run()
