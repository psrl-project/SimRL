"""A sweep that logs nothing and a re-run that logs everything must run the same simulation."""

from __future__ import annotations

import random

import pytest

from srl.cost.rollout import UnifiedRoofline
from srl.cost.training import FixedTrainingLatency, FixedTrainingMemory, TrainingCostModel
from srl.policy.psrl import PSRLPolicy
from srl.policy.verl import VerlPolicy
from srl.simulator import SimConfig, Simulator
from srl.simulator.measure import gated_values
from srl.telemetry import JsonlStore
from srl.workload.agentic import AgenticGroup, AgenticTrajectory, AgenticWorkload, ToolTurn
from srl.workload.grouped import GroupedWorkload

pytestmark = pytest.mark.core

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
    return VerlPolicy(staleness_threshold=2.0) if kind is VerlPolicy else kind()


def _sim(
    store,
    *,
    level: str,
    n_instances: int,
    kv_blocks: int,
    policy: type = VerlPolicy,
    staleness: int | None = None,
    backend: str = "native",
    training_latency: float = 0.5,
    **config,
) -> Simulator:
    if staleness is not None and "staleness_horizon" in config:
        raise TypeError("Pass the horizon as staleness= or staleness_horizon=, not both.")
    extra = ({} if staleness is None else {"staleness_horizon": staleness}) | config
    cfg = SimConfig(
        batch_size=2,
        group_size=_PER_GROUP,
        n_versions=4,
        agentic_workload=_workload(),
        workload=GroupedWorkload.from_lengths([32], [1]),
        kv_blocks=kv_blocks,
        token_budget=1024,
        n_instances=n_instances,
        telemetry_level=level,
        **extra,
    )
    return Simulator(
        rollout_cost=UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7),
        training_cost=TrainingCostModel(FixedTrainingLatency(training_latency), FixedTrainingMemory(0)),
        policy=_policy(policy),
        cfg=cfg,
        backend=backend,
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
def test_a_sweep_that_logs_nothing_equals_a_rerun_that_logs_everything(
    tmp_path, policy, n_instances, kv_blocks, staleness
):
    shape = {"n_instances": n_instances, "kv_blocks": kv_blocks, "policy": policy, "staleness": staleness}
    sweep = _sim(None, level="off", **shape)
    store = JsonlStore(tmp_path, overwrite=True)
    rerun = _sim(store, level="full", **shape)

    swept = sweep.run()
    rerun_result = rerun.run()
    store.close()

    assert _batches(sweep) and not _batches(rerun), "The two runs did not take the two engine paths."
    assert _fingerprint(swept) == _fingerprint(rerun_result), "Logging changed the simulation."
    disturbed = sum(r.num_aborts + r.num_preemptions for r in swept.consumed)
    assert disturbed > 0, "No request was aborted or preempted, so the scenario proves little."


def test_only_writing_the_per_event_occupancy_stream_keeps_the_engine_from_batching(tmp_path):
    kwargs = {"n_instances": 2, "kv_blocks": 200}

    def build(name: str, *, exclude=(), level="standard", store=True) -> Simulator:
        made = JsonlStore(tmp_path / name, overwrite=True, exclude=exclude) if store else None
        return _sim(made, level=level, **kwargs)

    assert not _batches(build("standard")), "Writing the instance stream should keep the engine unbatched."
    assert _batches(build("none", store=False)), "A missing store should let the engine batch."
    assert _batches(build("off", level="off")), "The off level should let the engine batch."
    assert _batches(build("ex", exclude=("instance",))), "Excluding the instance stream should let it batch."
    detailed = build("exd", exclude=("instance",), level="full")
    assert not _batches(detailed), "Writing the detail stream should keep it unbatched."


def test_the_three_levels_run_one_simulation_and_standard_and_full_write_the_same_requests(tmp_path):
    shape = {"n_instances": 2, "kv_blocks": 120, "policy": VerlPolicy, "staleness": None}
    runs = {}
    for level in ("off", "standard", "full"):
        store = None if level == "off" else JsonlStore(tmp_path / level, overwrite=True)
        sim = _sim(store, level=level, **shape)
        result = sim.run()
        if store is not None:
            store.close()
        runs[level] = (gated_values(sim, result, shape["n_instances"]), _fingerprint(result))

    assert runs["off"][0] == runs["standard"][0] == runs["full"][0], "The level changed a gated value."
    assert runs["off"][1] == runs["standard"][1] == runs["full"][1], "The level changed the simulation."

    standard = list(JsonlStore(tmp_path / "standard").iter("request"))
    full = list(JsonlStore(tmp_path / "full").iter("request"))
    turn_events = ("park", "hold", "resume")
    assert not [row for row in standard if row["event"] in turn_events], "Standard wrote a turn row."
    assert [row for row in full if row["event"] in turn_events], "Full wrote no turn row, so this proves little."
    lifecycle = [row for row in full if row["event"] not in turn_events]
    assert lifecycle == standard, "Standard and full disagree on the request lifecycle rows."
