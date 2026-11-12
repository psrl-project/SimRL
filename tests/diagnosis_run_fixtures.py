"""A real run with per-resident telemetry on, for diagnosis tests that must not depend on `psrl`.

`diagnosis_fixtures` builds its runs with `PSRLPolicy`, which needs the external `psrl` package. The
diagnosis readers read streams, not policy state, so a policy with no inventory is enough, at the
cost of the `buffer` stream being absent.
"""

from __future__ import annotations

from pathlib import Path

from diagnosis_fixtures import BLOCK_SIZE, TOKEN_BUDGET, _cost_model

from srl.cost.training import FixedTrainingLatency, FixedTrainingMemory, TrainingCostModel
from srl.policy.verl import VerlPolicy
from srl.simulator.config import SimConfig
from srl.simulator.simulator import Simulator
from srl.telemetry.store import JsonlStore
from srl.workload.grouped import GroupedWorkload
from srl.workload.trace import RequestGroup

LONG = 3000
SHORT = 120


def run_mixed_verl(
    tmp_path: Path,
    n_instances: int = 1,
    instance_detail: bool = True,
    batch_size: int = 2,
    uneven_siblings: bool = False,
):
    """One long group among shorts, publishes that abort, KV that preempts. Returns `(sim, trace_dir)`.

    `uneven_siblings` gives the two responses of every short group different lengths, the longer one
    first, so a group's members finish at different times and the last one recorded is not the last to
    finish. `batch_size` is the number of groups a training step consumes.
    """
    groups = [
        RequestGroup(
            group_id=group_id,
            prompt_len=64,
            output_lens=(LONG, LONG) if group_id == 3 else ((3 * SHORT, SHORT) if uneven_siblings else (SHORT, SHORT)),
        )
        for group_id in range(12 if batch_size <= 2 else 4 * batch_size)
    ]
    cfg = SimConfig(
        batch_size=batch_size,
        group_size=2,
        staleness_horizon=1,
        n_versions=3,
        n_instances=n_instances,
        kv_blocks=(LONG + 64) // BLOCK_SIZE + 8,
        block_size=BLOCK_SIZE,
        token_budget=TOKEN_BUDGET,
        workload=GroupedWorkload.from_groups(groups),
        log_telemetry=True,
        log_instance_detail=instance_detail,
    )
    trace_dir = tmp_path / "logs"
    store = JsonlStore(trace_dir, overwrite=True)
    sim = Simulator(
        rollout_cost=_cost_model(),
        training_cost=TrainingCostModel(FixedTrainingLatency(0.5), FixedTrainingMemory(0)),
        policy=VerlPolicy(staleness_threshold=2.0),
        cfg=cfg,
        store=store,
        backend="native",
    )
    sim.run()
    store.close()
    return sim, trace_dir
