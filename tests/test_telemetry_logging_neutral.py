"""A sweep that logs nothing and a replay that logs everything must run the same simulation."""

from __future__ import annotations

import random

import pytest

from srl.cost.rollout import UnifiedRoofline
from srl.cost.training import FixedTrainingLatency, FixedTrainingMemory, TrainingCostModel
from srl.policy.psrl import PSRLPolicy
from srl.policy.verl import VerlPolicy
from srl.simulator import SimConfig, Simulator
from srl.telemetry import JsonlStore
from srl.workload.agentic import AgenticGroup, AgenticTrajectory, AgenticWorkload, ToolTurn
from srl.workload.grouped import GroupedWorkload

_N_GROUPS = 12
_PER_GROUP = 4


def _workload() -> AgenticWorkload:
    """Multi-turn trajectories with varied lengths and tool latencies, so pauses and aborts occur."""
    rng = random.Random(0)
    groups = []
    for group_id in range(_N_GROUPS):
        trajectories = []
        for _ in range(_PER_GROUP):
            turns = tuple(
                ToolTurn(
                    tool_tokens=rng.randint(4, 40),
                    tool_latency=rng.uniform(0.2, 6.0),
                    next_gen_len=rng.randint(20, 200),
                )
                for _ in range(rng.randint(1, 4))
            )
            trajectories.append(AgenticTrajectory(first_gen_len=rng.randint(30, 300), turns=turns))
        groups.append(
            AgenticGroup(group_id=group_id, prompt_len=rng.randint(64, 256), trajectories=tuple(trajectories))
        )
    return AgenticWorkload.from_groups(groups)


def _policy(kind: type):
    return PSRLPolicy() if kind is PSRLPolicy else VerlPolicy(staleness_threshold=2.0)


def _sim(
    store,
    *,
    log_telemetry: bool,
    instance_detail: bool,
    n_instances: int,
    kv_blocks: int,
    policy: type = VerlPolicy,
    staleness: int | None = None,
) -> Simulator:
    extra = {} if staleness is None else {"staleness_horizon": staleness}
    cfg = SimConfig(
        batch_size=2,
        group_size=_PER_GROUP,
        n_versions=4,
        agentic_workload=_workload(),
        workload=GroupedWorkload.from_lengths([32], [1]),
        kv_blocks=kv_blocks,
        token_budget=1024,
        n_instances=n_instances,
        log_telemetry=log_telemetry,
        log_instance_detail=instance_detail,
        **extra,
    )
    return Simulator(
        rollout_cost=UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7),
        training_cost=TrainingCostModel(FixedTrainingLatency(0.5), FixedTrainingMemory(0)),
        policy=_policy(policy),
        cfg=cfg,
        backend="native",
        store=store,
    )


def _fingerprint(result) -> tuple:
    """Everything a downstream gate reads, per consumed request, in consumption order."""
    return (
        result.sim_time,
        [(r.rid, r.admit_time, r.complete_time, r.generated, r.num_aborts) for r in result.consumed],
    )


def _batches(sim: Simulator) -> bool:
    """Read the flag the engine acts on, not the telemetry predicate it is derived from."""
    return any(component.batches_iterations for component in sim._rollout_components)


SCENARIOS = [
    pytest.param(VerlPolicy, 2, 200, None, id="verl-2inst-kv200"),
    pytest.param(VerlPolicy, 4, 120, None, id="verl-4inst-kv120"),
    pytest.param(PSRLPolicy, 2, 120, 2, id="psrl-2inst-kv120-stale2"),
    pytest.param(PSRLPolicy, 4, 90, 1, id="psrl-4inst-kv90-stale1"),
]


@pytest.mark.parametrize(("policy", "n_instances", "kv_blocks", "staleness"), SCENARIOS)
def test_a_sweep_that_logs_nothing_equals_a_replay_that_logs_everything(
    tmp_path, policy, n_instances, kv_blocks, staleness
):
    shape = {"n_instances": n_instances, "kv_blocks": kv_blocks, "policy": policy, "staleness": staleness}
    sweep = _sim(None, log_telemetry=False, instance_detail=False, **shape)
    store = JsonlStore(tmp_path, overwrite=True)
    replay = _sim(store, log_telemetry=True, instance_detail=True, **shape)

    swept = sweep.run()
    replayed = replay.run()
    store.close()

    assert _batches(sweep) and not _batches(replay), "The two runs did not take the two engine paths."
    assert _fingerprint(swept) == _fingerprint(replayed), "Logging changed the simulation."
    disturbed = sum(r.num_aborts + r.num_preemptions for r in swept.consumed)
    assert disturbed > 0, "No request was aborted or preempted, so the scenario proves little."


def test_only_writing_the_per_event_occupancy_stream_keeps_the_engine_from_batching(tmp_path):
    kwargs = {"n_instances": 2, "kv_blocks": 200}

    def build(name: str, *, exclude=(), telemetry=True, detail=False, store=True) -> Simulator:
        made = JsonlStore(tmp_path / name, overwrite=True, exclude=exclude) if store else None
        return _sim(made, log_telemetry=telemetry, instance_detail=detail, **kwargs)

    assert not _batches(build("full")), "Writing the instance stream should keep the engine unbatched."
    assert _batches(build("none", store=False)), "A missing store should let the engine batch."
    assert _batches(build("off", telemetry=False)), "log_telemetry=False should let the engine batch."
    assert _batches(build("ex", exclude=("instance",))), "Excluding the instance stream should let it batch."
    assert not _batches(build("exd", exclude=("instance",), detail=True)), "instance_detail should keep it unbatched."
