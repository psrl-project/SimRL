"""state_digest: it covers the state its docstring lists, and it notices when any covered field changes."""

from __future__ import annotations

import dataclasses
import hashlib

import pytest
from test_telemetry_logging_neutral import _sim

from srl.component.agent.trajectory import PendingToolCall, Trajectory
from srl.component.coordinator import Lifecycle, Role, RoleKind
from srl.component.rollout.engine import ReqStatus, Request, Segment
from srl.component.rollout.engine.undo import NULL_RECORDER
from srl.component.rollout.router.request_queue import RouterQueue, SortKey
from srl.simulator.breakpoint import Pause, state_digest
from srl.simulator.breakpoint.digest import STEP_FIELDS
from srl.simulator.simulator import _PendingStep, _Resume
from srl.workload.agentic import ToolTurn

_FRESH_RID = 1000


def _advanced_sim(rounds: int = 2, *, n_instances: int = 2, kv_blocks: int = 120, backend: str = "native"):
    """A sim partway through a run, so the digest has non-empty containers to cover."""
    sim = _sim(None, level="off", n_instances=n_instances, kv_blocks=kv_blocks, backend=backend)
    for _ in range(rounds):
        sim._stage()
        batch = sim._next_batch(consume=True)
        if batch is not None:
            sim._start_training(batch)
        sim._run_engine()
    return sim


def _training_sim():
    """A sim at the moment a training step has just started, before the engine runs on."""
    sim = _advanced_sim(1)
    sim._stage()
    batch = sim._next_batch(consume=True)
    assert batch is not None, "The fixture did not produce a batch to train on."
    sim._start_training(batch)
    assert sim.training_system.step is not None
    return sim


def _request(rid: int = _FRESH_RID, group_id: int = 900, **fields) -> Request:
    return Request(rid=rid, prompt_len=32, target_len=64, v_traj=0, group_id=group_id, **fields)


def _rich_sim():
    """A mid-run sim with every digested container holding something.

    The natural run supplies the inventory, the instance queues, the parked tool
    calls and a training step. The containers a short run leaves empty are filled
    through the real inventory and queue transitions.
    """
    sim = _training_sim()
    inv = sim.inv

    staged = [_request(1010, group_id=901), _request(1011, group_id=901)]
    inv.stage(staged, [Trajectory(request=req) for req in staged])

    dropped = _request(1020, group_id=902)
    inv.drop([dropped], {902: "test"})

    for rid in (1033, 1031, 1039, 1030):
        sim.router.queue.push(_request(rid, group_id=903), t=sim.t)
    sim.router.queue.push(dataclasses.replace(_request(1032, group_id=903), v_traj=1), t=sim.t)

    assert sim.instances[0].add_request(_request(1090, group_id=906), sim.t), "The instance refused the request."

    group = [_request(1050 + i, group_id=904) for i in range(inv.group_size)]
    for req in group:
        inv.trajectories[req.rid] = Trajectory(request=req)
        inv.inflight.append(req)
    for req in group[:-1]:
        assert inv.retire(req) is None
    inv.release([_request(1060 + i, group_id=905) for i in range(inv.group_size)])

    first = next(iter(inv.trajectories.values()))
    first.pending_turns.append(ToolTurn(tool_tokens=3, tool_latency=1.5, next_gen_len=9))
    first.tool_wait = PendingToolCall(fire_time=sim.t + 2.0, tool_tokens=4, next_gen_len=5)

    sim._resume = _Resume(had_batch=True, before=(sim.t, 1, 2, 3))
    sim._paused_at = sim.t + 0.5
    # A batch whose step waits for training's GPUs, and the rollout set it put to sleep,
    # belong to a colocated take this disaggregated run never performs.
    sim._pending_step = _PendingStep(
        batch=[_request(1085, group_id=908)],
        taken_at=sim.t - 0.25,
        dropped_before=len(sim.inv.dropped),
        n_interrupted=1,
        interrupted_reprefill_tokens=17,
    )
    sim._slept_for_training = frozenset({Role(RoleKind.ROLLOUT, 0)})
    sim._woke_training = True
    return sim


def _preempting_sim():
    sim = _advanced_sim(1, n_instances=2, kv_blocks=90)
    assert sum(inst.n_preemptions for inst in sim.instances) > 0, "The fixture preempted nothing."
    return sim


def test_a_pause_carries_the_time_and_the_version():
    pause = Pause(t=12.5, train_version=3)
    assert pause.t == 12.5
    assert pause.train_version == 3


def test_a_pause_is_frozen():
    pause = Pause(t=1.0, train_version=0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        pause.t = 2.0


def test_the_digest_of_one_state_equals_itself():
    sim = _rich_sim()
    assert state_digest(sim) == state_digest(sim)


def test_the_digest_does_not_touch_the_router_queue_layout():
    sim = _rich_sim()
    layers = {version: list(layer) for version, layer in sim.router.queue._layers.items()}
    seq = sim.router.queue._seq
    state_digest(sim)
    assert {v: list(layer) for v, layer in sim.router.queue._layers.items()} == layers
    assert sim.router.queue._seq == seq


def test_the_fixture_leaves_no_covered_container_empty():
    digest = state_digest(_rich_sim())
    empty = [key for key, value in digest.items() if value is None or value == [] or value == {}]
    assert not empty, f"Containers empty in the rich fixture, so mutating them proves nothing: {empty}"
    for inst_id, inst in digest["instances"].items():
        assert inst["waiting"] or inst["running"], f"Instance {inst_id} holds nothing."
    assert any(inst["running"] for inst in digest["instances"].values()), "No instance is running anything."
    assert any(inst["waiting"] for inst in digest["instances"].values()), "No instance is waiting on anything."


def test_a_natural_mid_run_state_has_running_requests_and_parked_tool_calls():
    sim = _advanced_sim(3)
    digest = state_digest(sim)
    assert any(inst["running"] for inst in digest["instances"].values())
    assert any(traj["tool_wait"] is not None for traj in digest["trajectories"].values())


def test_a_natural_preempting_state_digests_the_preemption_counts():
    sim = _preempting_sim()
    digest = state_digest(sim)
    assert sum(inst["n_preemptions"] for inst in digest["instances"].values()) > 0
    before = digest["instances"][0]["n_preemptions"]
    sim.instances[0].n_preemptions += 1
    assert state_digest(sim)["instances"][0]["n_preemptions"] == before + 1


def test_the_digest_is_order_independent_within_a_container():
    sim = _advanced_sim()
    assert len(sim.inv.consumed) > 1, "Need at least two requests to reorder."
    before = state_digest(sim)
    sim.inv.consumed.reverse()
    assert state_digest(sim) == before, "Container order is not semantic and must not be digested."


# --- order is digested where order decides what happens next ------------------


def test_reordering_an_instances_waiting_queue_moves_the_digest():
    """The step loop admits from the head of `waiting` and preemption prepends to it."""
    sim = _advanced_sim(2)
    inst = next(i for i in sim.instances if len(i.waiting) > 1)
    before = state_digest(sim)
    inst.waiting.reverse()
    assert state_digest(sim) != before, "Waiting order decides who runs next and must be digested."


def test_reordering_an_instances_running_list_moves_the_digest():
    """An instance decodes `running[:n_decode]`, so which requests lead the list matters."""
    sim = _advanced_sim(3)
    inst = next(i for i in sim.instances if len(i.running) > 1)
    before = state_digest(sim)
    inst.running.reverse()
    assert state_digest(sim) != before, "Running order decides who decodes and must be digested."


def test_reordering_the_ready_groups_moves_the_digest():
    """A policy can take `ready_groups[:batch_size]`, so which groups lead matters."""
    sim = _rich_sim()
    sim.inv.release([_request(1070 + i, group_id=907) for i in range(sim.inv.group_size)])
    assert len(sim.inv.ready_groups) > 1, "Need at least two ready groups to reorder."
    before = state_digest(sim)
    sim.inv.ready_groups.reverse()
    assert state_digest(sim) != before, "Ready group order decides the next batch and must be digested."


def test_reordering_the_ready_list_moves_the_digest():
    sim = _rich_sim()
    assert len(sim.inv.ready) > 1, "Need at least two ready requests to reorder."
    before = state_digest(sim)
    sim.inv.ready.reverse()
    assert state_digest(sim) != before, "Ready order must be digested."


# --- the router queue is digested in priority order ---------------------------


def _queued_digest(sim):
    return state_digest(sim)["router_queue"]


def test_the_router_queue_is_digested_in_priority_order_not_heap_layout():
    sim = _sim(None, level="off", n_instances=1, kv_blocks=120)
    queue = sim.router.queue
    assert queue.sort_key is SortKey.SMALL_ID
    for rid in (5, 3, 9, 1):
        queue.push(_request(rid), t=0.0)
    queue.push(dataclasses.replace(_request(2), v_traj=1), t=0.0)
    stored = [entry[2].rid for entry in queue._layers[0]]
    assert stored != sorted(stored), "The heap happens to be stored sorted, so this proves nothing."

    # Versions oldest first, then ascending tie break. Seq counts pushes.
    assert _queued_digest(sim) == [
        [0, 1, 4, 1],
        [0, 3, 2, 3],
        [0, 5, 1, 5],
        [0, 9, 3, 9],
        [1, 2, 5, 2],
    ]


def test_the_router_queue_order_matches_what_drain_would_yield():
    sim = _sim(None, level="off", n_instances=1, kv_blocks=120)
    queue = sim.router.queue
    for rid in (8, 2, 6, 4, 7):
        queue.push(_request(rid), t=0.0)
    queue.push(dataclasses.replace(_request(3), v_traj=1), t=0.0)
    digested = [entry[3] for entry in _queued_digest(sim)]
    assert digested == [req.rid for req in queue.drain()]


def test_equal_tie_breaks_are_ordered_by_arrival():
    sim = _sim(None, level="off", n_instances=1, kv_blocks=120)
    sim.router.queue = RouterQueue(SortKey.SHORT_LENGTH)
    queue = sim.router.queue
    for rid, prompt_len in ((20, 5), (21, 30), (22, 10), (23, 10)):
        req = _request(rid)
        req.prompt_len = prompt_len
        queue.push(req, t=0.0)
    stored = [entry[2].rid for entry in queue._layers[0]]
    assert stored.index(23) < stored.index(22), "The heap kept the tied pair in arrival order, so this proves nothing."

    assert [entry[3] for entry in _queued_digest(sim)] == [20, 22, 23, 21]
    assert [entry[1] for entry in _queued_digest(sim)] == [5, 10, 10, 30]


def test_the_router_queue_digest_changes_when_a_priority_key_changes():
    sim = _rich_sim()
    before = state_digest(sim)["router_queue"]
    layer = sim.router.queue._layers[0]
    tie_break, seq, req = layer[0]
    layer[0] = (tie_break, seq + 100, req)
    assert state_digest(sim)["router_queue"] != before


# --- every digested key has a mutation that moves it -------------------------

_TOP_LEVEL = {
    "t": lambda sim: setattr(sim, "t", sim.t + 1.0),
    "train_version": lambda sim: setattr(sim, "train_version", sim.train_version + 1),
    "rollout_version": lambda sim: setattr(sim, "rollout_version", sim.rollout_version + 1),
    "next_rid": lambda sim: setattr(sim, "next_rid", sim.next_rid + 1),
    "next_group_id": lambda sim: setattr(sim, "next_group_id", sim.next_group_id + 1),
    "ingress_group_credits": lambda sim: setattr(sim, "_ingress_group_credits", sim._ingress_group_credits + 1),
    "ingress_granted": lambda sim: setattr(sim, "_ingress_granted", sim._ingress_granted + 1),
    "idle_rounds": lambda sim: setattr(sim, "_idle_rounds", sim._idle_rounds + 1),
    "resume": lambda sim: setattr(sim, "_resume", None),
    "paused_at": lambda sim: setattr(sim, "_paused_at", sim._paused_at + 1.0),
    "requests": lambda sim: setattr(sim.inv.consumed[0], "generated", sim.inv.consumed[0].generated + 1),
    "staged": lambda sim: sim.inv.staged.pop(next(iter(sim.inv.staged))),
    "admitted_group_ids": lambda sim: sim.inv.admitted_group_ids.add(10_000),
    "inflight": lambda sim: sim.inv.inflight.pop(),
    "pending": lambda sim: sim.inv.pending[next(iter(sim.inv.pending))].pop(),
    "ready": lambda sim: sim.inv.ready.pop(),
    "ready_groups": lambda sim: sim.inv.ready_groups.append([sim.inv.consumed[0]]),
    "consumed": lambda sim: sim.inv.consumed.pop(),
    "dropped": lambda sim: sim.inv.dropped.pop(),
    "dropped_reasons": lambda sim: sim.inv.dropped_reasons.__setitem__(
        0, (sim.inv.dropped_reasons[0][0], "another reason")
    ),
    "n_admitted": lambda sim: setattr(sim.inv, "n_admitted", sim.inv.n_admitted + 1),
    "n_consumed": lambda sim: setattr(sim.inv, "n_consumed", sim.inv.n_consumed + 1),
    "trajectories": lambda sim: sim.inv.trajectories.pop(next(iter(sim.inv.trajectories))),
    "instances": lambda sim: setattr(sim.instances[0], "t_local", sim.instances[0].t_local + 1.0),
    "router_queue": lambda sim: sim.router.queue.pop(),
    "coordinator": lambda sim: _COORDINATOR["desired"](sim),
    "pending_step": lambda sim: setattr(
        sim,
        "_pending_step",
        dataclasses.replace(sim._pending_step, taken_at=sim._pending_step.taken_at + 1.0),
    ),
    "slept_for_training": lambda sim: setattr(sim, "_slept_for_training", frozenset()),
    "woke_training": lambda sim: setattr(sim, "_woke_training", not sim._woke_training),
    "training_step": lambda sim: setattr(sim.training_system, "_step", None),
}


def test_every_digested_key_is_covered_by_a_mutation():
    assert set(state_digest(_rich_sim())) == set(_TOP_LEVEL)


@pytest.mark.parametrize("key", sorted(_TOP_LEVEL))
def test_mutating_the_state_behind_a_key_moves_that_key(key):
    sim = _rich_sim()
    before = state_digest(sim)
    _TOP_LEVEL[key](sim)
    after = state_digest(sim)
    assert before[key] != after[key], f"Mutating the state behind {key!r} did not move it."


# --- coordinator fields ----------------------------------------------------------


def _coordinator_mutations():
    def desired(sim):
        # A plan that sleeps everything is a real desire change, and keeps the coordinator
        # consistent for the fields digested beside this one.
        sim.coordinator.apply(sim.coordinator.plan(frozenset()), t=sim.t)

    def resources(sim):
        pod = next(iter(sim.coordinator._pods))
        state = next(iter(sim.coordinator._pods[pod].values()))
        state.lifecycle = Lifecycle.SLEEPING
        state.ready_at = sim.t + 1.0

    def assignment_version(sim):
        sim.coordinator._assignment = dataclasses.replace(sim.coordinator.assignment, version=1)

    return {
        "desired": desired,
        "resources": resources,
        "assignment_version": assignment_version,
    }


_COORDINATOR = _coordinator_mutations()


def test_every_coordinator_field_is_covered_by_a_mutation():
    assert set(state_digest(_rich_sim())["coordinator"]) == set(_COORDINATOR)


def test_the_coordinator_section_is_not_empty_in_the_fixture():
    coordinator = state_digest(_rich_sim())["coordinator"]
    assert coordinator["desired"], "The fixture desires nothing awake."
    assert coordinator["resources"], "The fixture digests no tenant's lifecycle."


@pytest.mark.parametrize("field", sorted(_COORDINATOR))
def test_mutating_a_coordinator_field_moves_that_field(field):
    sim = _rich_sim()
    before = state_digest(sim)["coordinator"]
    _COORDINATOR[field](sim)
    after = state_digest(sim)["coordinator"]
    assert before[field] != after[field], f"Mutating coordinator {field!r} did not move it."


_RESUME_FIELDS = {
    "dropped": lambda sim: setattr(sim, "_resume", None),
    "had_batch": lambda sim: setattr(sim, "_resume", _Resume(not sim._resume.had_batch, sim._resume.before)),
    "before": lambda sim: setattr(
        sim, "_resume", _Resume(sim._resume.had_batch, (sim._resume.before[0] + 1.0, *sim._resume.before[1:]))
    ),
}


@pytest.mark.parametrize("name", sorted(_RESUME_FIELDS))
def test_every_field_of_the_resume_record_moves_the_digest(name):
    sim = _rich_sim()
    before = state_digest(sim)["resume"]
    _RESUME_FIELDS[name](sim)
    assert state_digest(sim)["resume"] != before, f"Mutating {name!r} of the resume record did not move it."


@pytest.mark.parametrize("key", ["staged", "pending", "ready", "ready_groups", "inflight", "dropped"])
def test_the_fixture_gives_every_inventory_container_something_to_digest(key):
    assert state_digest(_rich_sim())[key], f"{key!r} is empty in the fixture."


# --- per-instance fields ---------------------------------------------------------


def _instance_mutations():
    def free_blocks(sim):
        sim.instances[0].free_blocks = lambda: -1

    def committed_blocks(sim):
        sim.instances[0].committed_blocks = lambda: -1

    def step_stats(sim):
        inst = sim.instances[0]
        inst.step_stats.append(inst.step_stats[-1])

    def step_rows(sim):
        sim.instances[0].step_stats[0].dt += 1.0

    def kv(sim):
        sim.instances[0].kv.queries += 1

    def waiting(sim):
        sim.instances[0].waiting.append(_request(1070))

    def running(sim):
        sim.instances[0].running.append(_request(1071))

    return {
        "t_local": lambda sim: setattr(sim.instances[0], "t_local", sim.instances[0].t_local + 1.0),
        "waiting": waiting,
        "running": running,
        "free_blocks": free_blocks,
        "committed_blocks": committed_blocks,
        "n_step_stats": step_stats,
        "step_rows": step_rows,
        "kv": kv,
        "n_preemptions": lambda sim: setattr(sim.instances[0], "n_preemptions", sim.instances[0].n_preemptions + 1),
    }


_INSTANCE = _instance_mutations()


def test_every_instance_field_is_covered_by_a_mutation():
    assert set(state_digest(_rich_sim())["instances"][0]) == set(_INSTANCE)


@pytest.mark.parametrize("field", sorted(_INSTANCE))
def test_mutating_an_instance_field_moves_that_field(field):
    sim = _rich_sim()
    before = state_digest(sim)["instances"][0]
    _INSTANCE[field](sim)
    after = state_digest(sim)["instances"][0]
    assert before[field] != after[field], f"Mutating instance {field!r} did not move it."


def test_one_instance_changing_does_not_move_another():
    sim = _rich_sim()
    before = state_digest(sim)["instances"][1]
    sim.instances[0].n_preemptions += 1
    assert state_digest(sim)["instances"][1] == before


def test_the_digest_keeps_instances_apart_by_id():
    sim = _rich_sim()
    assert set(state_digest(sim)["instances"]) == {inst.instance_id for inst in sim.instances}


# --- training step fields --------------------------------------------------------

_STEP = {
    "deadline": lambda step, req: setattr(step, "deadline", step.deadline + 1.0),
    "started_at": lambda step, req: setattr(step, "started_at", step.started_at + 1.0),
    "dropped_before": lambda step, req: setattr(step, "dropped_before", step.dropped_before + 1),
    "train_time": lambda step, req: setattr(step, "train_time", step.train_time + 1.0),
    "sync_time": lambda step, req: setattr(step, "sync_time", step.sync_time + 1.0),
    "recompute_time": lambda step, req: setattr(step, "recompute_time", step.recompute_time + 1.0),
    "total_tokens": lambda step, req: setattr(step, "total_tokens", step.total_tokens + 1),
    "batch": lambda step, req: step.batch.append(req),
}


def test_every_training_step_field_is_covered_by_a_mutation():
    assert set(state_digest(_training_sim())["training_step"]) == set(_STEP)


@pytest.mark.parametrize("field", sorted(_STEP))
def test_mutating_a_training_step_field_moves_that_field(field):
    sim = _training_sim()
    before = state_digest(sim)["training_step"]
    _STEP[field](sim.training_system.step, _request(1080))
    after = state_digest(sim)["training_step"]
    assert before[field] != after[field], f"Mutating step {field!r} did not move it."


def test_a_running_step_differs_from_an_idle_one():
    sim = _training_sim()
    running = state_digest(sim)
    sim.training_system._step = None
    assert state_digest(sim)["training_step"] is None
    assert running["training_step"] is not None


# --- trajectory content ------------------------------------------------------------

_TRAJECTORY = {
    "rid": lambda traj: setattr(traj, "request", dataclasses.replace(traj.request, rid=traj.request.rid + 5000)),
    "pending_turns": lambda traj: traj.pending_turns.append(ToolTurn(tool_tokens=1, tool_latency=0.5, next_gen_len=2)),
    "tool_wait": lambda traj: setattr(
        traj,
        "tool_wait",
        PendingToolCall(fire_time=1.0, tool_tokens=1, next_gen_len=2) if traj.tool_wait is None else None,
    ),
}


def test_every_trajectory_field_is_covered_by_a_mutation():
    sim = _rich_sim()
    assert set(next(iter(state_digest(sim)["trajectories"].values()))) == set(_TRAJECTORY)


@pytest.mark.parametrize("field", sorted(_TRAJECTORY))
def test_mutating_a_trajectory_field_moves_that_field(field):
    sim = _rich_sim()
    rid = next(iter(sim.inv.trajectories))
    before = state_digest(sim)["trajectories"][rid]
    _TRAJECTORY[field](sim.inv.trajectories[rid])
    after = state_digest(sim)["trajectories"][rid]
    assert before[field] != after[field], f"Mutating trajectory {field!r} did not move it."


@pytest.mark.parametrize("field", ["tool_tokens", "tool_latency", "next_gen_len"])
def test_each_pending_turn_field_is_digested(field):
    sim = _rich_sim()
    traj = next(t for t in sim.inv.trajectories.values() if t.pending_turns)
    before = state_digest(sim)["trajectories"][traj.tid]
    turn = traj.pending_turns[0]
    traj.pending_turns[0] = dataclasses.replace(turn, **{field: getattr(turn, field) + 1})
    assert state_digest(sim)["trajectories"][traj.tid] != before


@pytest.mark.parametrize("field", ["fire_time", "tool_tokens", "next_gen_len"])
def test_each_tool_wait_field_is_digested(field):
    sim = _rich_sim()
    traj = next(t for t in sim.inv.trajectories.values() if t.tool_wait is not None)
    before = state_digest(sim)["trajectories"][traj.tid]
    wait = traj.tool_wait
    traj.tool_wait = dataclasses.replace(wait, **{field: getattr(wait, field) + 1})
    assert state_digest(sim)["trajectories"][traj.tid] != before


# --- per-request state --------------------------------------------------------------

_SCALAR_FIELDS = (
    "prompt_len",
    "target_len",
    "v_traj",
    "group_id",
    "group_index",
    "source_group_id",
    "instance_id",
    "admit_time",
    "dispatch_time",
    "arrival_time",
    "priority",
    "generated",
    "prefilled",
    "complete_time",
    "consume_version",
    "num_aborts",
    "num_preemptions",
    "num_reroutes",
    "router_enqueue_time",
    "reprefill_tokens",
    "prefix_hit_tokens",
    "shared_prefix_boundary",
)


def _bump(req, field: str) -> None:
    """Change one request field to a value it does not hold."""
    value = getattr(req, field)
    setattr(req, field, 1 if value is None else value + 1)


def test_every_request_field_an_event_or_the_router_changes_is_digested():
    request_fields = {f.name for f in dataclasses.fields(Request)}
    expected = set(_SCALAR_FIELDS) | {"status", "segments"}
    assert expected <= request_fields
    digested = set(next(iter(state_digest(_rich_sim())["requests"].values())))
    assert digested == expected


@pytest.mark.parametrize("field", _SCALAR_FIELDS)
def test_a_changed_request_scalar_moves_the_digest(field):
    sim = _rich_sim()
    req = sim.inv.consumed[0]
    before = state_digest(sim)["requests"][req.rid]
    _bump(req, field)
    after = state_digest(sim)["requests"][req.rid]
    assert before[field] != after[field], f"Request field {field!r} is not digested."


def test_a_changed_request_status_moves_the_digest():
    sim = _rich_sim()
    req = sim.inv.consumed[0]
    before = state_digest(sim)["requests"][req.rid]["status"]
    req.status = ReqStatus.PREEMPTED if req.status is not ReqStatus.PREEMPTED else ReqStatus.DONE
    assert state_digest(sim)["requests"][req.rid]["status"] != before


def test_the_status_is_digested_by_its_name():
    sim = _rich_sim()
    req = sim.inv.consumed[0]
    assert state_digest(sim)["requests"][req.rid]["status"] == req.status.name


def test_a_new_segment_moves_the_digest():
    sim = _rich_sim()
    req = sim.inv.consumed[0]
    before = state_digest(sim)["requests"][req.rid]["segments"]
    req.segments.append(Segment(version=99, tokens=1))
    assert state_digest(sim)["requests"][req.rid]["segments"] != before


def test_growing_the_last_segment_in_place_moves_the_digest():
    sim = _rich_sim()
    req = next(r for r in sim.inv.consumed if r.segments)
    before = state_digest(sim)["requests"][req.rid]["segments"]
    req.segments[-1].tokens += 1
    assert state_digest(sim)["requests"][req.rid]["segments"] != before


def test_two_states_with_the_same_membership_but_different_progress_differ():
    first, second = _rich_sim(), _rich_sim()
    assert state_digest(first) == state_digest(second), "Two builds of one fixture should agree."
    second.inv.inflight[0].generated += 7
    assert state_digest(first) != state_digest(second)
    assert state_digest(first)["inflight"] == state_digest(second)["inflight"]


def _place_in_instance_waiting(sim, req):
    sim.instances[0].waiting.append(req)


def _place_in_instance_running(sim, req):
    sim.instances[0].running.append(req)


def _place_in_router_queue(sim, req):
    sim.router.queue.push(req, t=sim.t)


def _place_in_training_batch(sim, req):
    sim.training_system.step.batch.append(req)


def _place_in_staged(sim, req):
    sim.inv.staged[req.group_id] = [req]


def _place_in_inflight(sim, req):
    sim.inv.inflight.append(req)


def _place_in_pending(sim, req):
    sim.inv.pending[req.group_id] = [req]


def _place_in_ready(sim, req):
    sim.inv.ready.append(req)


def _place_in_ready_groups(sim, req):
    sim.inv.ready_groups.append([req])


def _place_in_consumed(sim, req):
    sim.inv.consumed.append(req)


def _place_in_dropped(sim, req):
    sim.inv.dropped.append(req)


def _place_in_dropped_reasons(sim, req):
    sim.inv.dropped_reasons.append((req, "test"))


def _place_in_trajectories(sim, req):
    sim.inv.trajectories[req.rid] = Trajectory(request=req)


_SOURCES = {
    "staged": _place_in_staged,
    "inflight": _place_in_inflight,
    "pending": _place_in_pending,
    "ready": _place_in_ready,
    "ready_groups": _place_in_ready_groups,
    "consumed": _place_in_consumed,
    "dropped": _place_in_dropped,
    "dropped_reasons": _place_in_dropped_reasons,
    "trajectories": _place_in_trajectories,
    "instance_waiting": _place_in_instance_waiting,
    "instance_running": _place_in_instance_running,
    "router_queue": _place_in_router_queue,
    "training_batch": _place_in_training_batch,
}


@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_a_request_held_only_by_one_container_is_digested_with_its_progress(source):
    sim = _rich_sim()
    req = _request(2000, group_id=950)
    _SOURCES[source](sim, req)
    digest = state_digest(sim)
    assert req.rid in digest["requests"], f"A request held only by {source} is not reachable."
    before = digest["requests"][req.rid]
    req.prefilled += 5
    req.generated += 3
    req.num_preemptions += 1
    after = state_digest(sim)["requests"][req.rid]
    assert before != after
    assert (after["prefilled"], after["generated"], after["num_preemptions"]) == (5, 3, 1)


def test_the_request_table_has_every_request_the_containers_name():
    digest = state_digest(_rich_sim())
    named = set()
    for key in ("inflight", "ready", "consumed", "dropped"):
        named |= set(digest[key])
    for key in ("staged", "pending"):
        for rids in digest[key].values():
            named |= set(rids)
    for rids in digest["ready_groups"]:
        named |= set(rids)
    for inst in digest["instances"].values():
        named |= set(inst["waiting"]) | set(inst["running"])
    named |= set(digest["training_step"]["batch"])
    named |= {entry[3] for entry in digest["router_queue"]}
    assert named <= set(digest["requests"])


# --- the digest looks inside each instance's KV pool -------------------------


def _kv(sim, iid=0):
    return state_digest(sim)["instances"][iid]["kv"]


def _raw_kv_facts(inst) -> dict:
    """What the fixture's KV pool holds, read from the engine itself and never from the digest."""
    if hasattr(inst, "debug_kv_state"):
        raw = inst.debug_kv_state()
        return {
            "held": {rid: list(ids) for rid, ids in raw["held"].items()},
            "free_list": list(raw["free_list"]),
            "free_list_reverse": list(raw["free_list_reverse"]),
            "n_cached": dict(raw["n_cached"]),
            "n_hash_map": len(raw["hash_map"]),
            "refs": [ref for ref, _ in raw["blocks"]],
            "hashed": [h for _, h in raw["blocks"] if h is not None],
            "eviction_count": raw["eviction_count"],
            "queries": inst.kv_queries,
            "hits": inst.kv_hits,
            "n_blocks": len(raw["blocks"]),
        }
    kv = inst.kv
    pool = kv.pool
    return {
        "held": {rid: [b.block_id for b in blocks] for rid, blocks in kv._held.items()},
        "free_list": list(pool.free_list_ids()),
        "free_list_reverse": list(pool.free_list_ids_reversed()),
        "n_cached": dict(kv._n_cached),
        "n_hash_map": len(pool._hash_to_block),
        "refs": [b.ref_cnt for b in pool.blocks],
        "hashed": [b.block_hash for b in pool.blocks if b.block_hash is not None],
        "eviction_count": pool.eviction_count,
        "queries": kv.queries,
        "hits": kv.hits,
        "n_blocks": len(pool.blocks),
    }


def _assert_kv_fixture_has_structure(sim, iid: int = 0) -> None:
    """The state the KV tests rely on, asserted on the engine so a degraded digest cannot satisfy it."""
    facts = _raw_kv_facts(sim.instances[iid])
    held = facts["held"]
    fleet_held = [rid for inst in sim.instances for rid in _raw_kv_facts(inst)["held"]]
    free = facts["free_list"]
    assert held, "The instance held no request, so the held map is untested."
    assert any(len(ids) > 1 for ids in held.values()), "No request held more than one block."
    assert any(len(ids) > 1 and ids != ids[::-1] for ids in held.values()), "Reversing every held list is a no-op."
    assert len(fleet_held) > 1, "Only one request is held across the fleet."
    assert len(free) > 4, "The free list is too short to reorder."
    assert free != sorted(free), "The free list is in id order, so an order bug hides."
    assert free != free[::-1], "Reversing the free list is a no-op."
    assert facts["free_list_reverse"] == free[::-1], "The free list reads differently backward."
    assert facts["n_cached"], "No request has a cached count."
    assert facts["n_hash_map"] > 1, "The hash map has fewer than two entries."
    assert any(ref > 0 for ref in facts["refs"]), "No block is referenced."
    assert facts["hashed"], "No block carries a hash."
    assert facts["eviction_count"] > 0, "The pool never evicted."
    assert facts["queries"] > 0 and facts["hits"] > 0, "The pool saw no query or no hit."
    assert facts["queries"] != facts["hits"], "Queries equal hits, so swapping them hides."


_KV_KEYS = {
    "free_list",
    "free_list_reverse",
    "held",
    "n_cached",
    "hash_map",
    "blocks",
    "eviction_count",
    "queries",
    "hits",
}


@pytest.mark.parametrize("backend", ["native", "cpp"])
def test_the_digest_carries_the_full_kv_state(backend):
    sim = _advanced_sim(3, backend=backend)
    _assert_kv_fixture_has_structure(sim)
    kv = _kv(sim)
    assert set(kv) == _KV_KEYS
    assert isinstance(kv["free_list"], list)
    assert len(kv["blocks"]) == _raw_kv_facts(sim.instances[0])["n_blocks"]


_JSON_LEAVES = (int, float, str, bool, type(None))


def _assert_json_native(value, where="kv") -> None:
    """Only lists, dicts and scalar leaves, with no tuple left to be silently turned into a list."""
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, (int, str)), f"{where} has a {type(key).__name__} key."
            _assert_json_native(item, f"{where}[{key!r}]")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_json_native(item, f"{where}[{index}]")
    else:
        assert isinstance(value, _JSON_LEAVES), f"{where} is a {type(value).__name__}, not a JSON type."


@pytest.mark.parametrize("backend", ["native", "cpp"])
def test_the_kv_digest_is_plain_data_with_a_stable_shape(backend):
    import json

    sim = _advanced_sim(3, backend=backend)
    _assert_kv_fixture_has_structure(sim)
    kv = _kv(sim)
    assert json.dumps(kv, sort_keys=True)
    _assert_json_native(kv)
    assert all(isinstance(entry, list) and len(entry) == 2 for entry in kv["hash_map"])
    assert all(isinstance(key, list) for key, _ in kv["hash_map"])


def _mutate_kv_native(sim, field):
    inst = sim.instances[0]
    pool = inst.kv.pool
    if field == "free_list_order":
        free = pool.free_list_ids()
        assert len(free) > 2, "Too few free blocks to reorder."
        first = pool.blocks[free[0]]
        pool._free.remove(first, NULL_RECORDER)
        pool._free.append(first, NULL_RECORDER)
    elif field == "free_list_reverse":
        free = pool.free_list_ids()
        assert len(free) > 3, "Too few free blocks to skip one backward."
        skipper, skipped_over, new_prev = (pool.blocks[free[k]] for k in (3, 2, 1))
        assert skipper.prev_free is skipped_over and skipped_over.prev_free is new_prev
        skipper.prev_free = new_prev
        assert pool.free_list_ids() == free, "The edit changed the forward walk."
    elif field == "held":
        rid = next(rid for rid, blocks in inst.kv._held.items() if len(blocks) > 1)
        inst.kv._held[rid] = list(reversed(inst.kv._held[rid]))
    elif field == "n_cached":
        rid = next(iter(inst.kv._n_cached))
        inst.kv._n_cached[rid] += 1
    elif field == "ref_cnt":
        next(b for b in pool.blocks if b.ref_cnt > 0).ref_cnt += 1
    elif field == "block_hash":
        block = next(b for b in pool.blocks if b.block_hash is not None)
        block._block_hash = ("r", -1, 0)
    elif field == "hash_map":
        pool._hash_to_block.pop(next(iter(pool._hash_to_block)))
    elif field == "eviction_count":
        pool.eviction_count += 1
    elif field == "queries":
        inst.kv.queries += 1
    elif field == "hits":
        inst.kv.hits += 1
    else:
        raise AssertionError(field)


_KV_FIELDS = [
    "free_list_order",
    "free_list_reverse",
    "held",
    "n_cached",
    "ref_cnt",
    "block_hash",
    "hash_map",
    "eviction_count",
    "queries",
    "hits",
]


@pytest.mark.parametrize("field", _KV_FIELDS)
def test_changing_native_kv_state_moves_the_digest(field):
    sim = _advanced_sim(3)
    _assert_kv_fixture_has_structure(sim)
    before = state_digest(sim)
    _mutate_kv_native(sim, field)
    assert state_digest(sim) != before, f"A changed {field} did not move the digest."


def test_a_wrong_prev_free_moves_only_the_reverse_free_list_key():
    sim = _advanced_sim(3)
    _assert_kv_fixture_has_structure(sim)
    before = _kv(sim)
    _mutate_kv_native(sim, "free_list_reverse")
    after = _kv(sim)
    assert before["free_list_reverse"] != after["free_list_reverse"]
    assert {k: v for k, v in before.items() if k != "free_list_reverse"} == {
        k: v for k, v in after.items() if k != "free_list_reverse"
    }


class _CountersOverridden:
    """A C++ instance with its two read-only KV counters replaced, everything else forwarded."""

    def __init__(self, inst, *, kv_queries: int, kv_hits: int):
        self._inst = inst
        self.kv_queries = kv_queries
        self.kv_hits = kv_hits

    def __getattr__(self, name):
        return getattr(self._inst, name)


def _edit_free_list(raw):
    raw["free_list"].reverse()


def _edit_free_list_reverse(raw):
    raw["free_list_reverse"].reverse()


def _edit_held(raw):
    rid, ids = next((rid, ids) for rid, ids in raw["held"].items() if len(ids) > 1 and ids != ids[::-1])
    raw["held"][rid] = ids[::-1]


def _edit_n_cached(raw):
    rid = next(iter(raw["n_cached"]))
    raw["n_cached"][rid] += 1


def _edit_hash_map(raw):
    raw["hash_map"].pop(next(iter(raw["hash_map"])))


def _edit_blocks_ref(raw):
    index = next(i for i, (ref, _) in enumerate(raw["blocks"]) if ref > 0)
    ref, h = raw["blocks"][index]
    raw["blocks"][index] = (ref + 1, h)


def _edit_blocks_hash(raw):
    index = next(i for i, (_, h) in enumerate(raw["blocks"]) if h is not None)
    ref, _ = raw["blocks"][index]
    raw["blocks"][index] = (ref, (True, -1, 0))


def _edit_eviction_count(raw):
    raw["eviction_count"] += 1


def _edited_raw(original, edit):
    raw = original()
    edit(raw)
    return raw


_CPP_RAW_EDITS = {
    "free_list": ("free_list", _edit_free_list),
    "free_list_reverse": ("free_list_reverse", _edit_free_list_reverse),
    "held": ("held", _edit_held),
    "n_cached": ("n_cached", _edit_n_cached),
    "hash_map": ("hash_map", _edit_hash_map),
    "blocks_ref": ("blocks", _edit_blocks_ref),
    "blocks_hash": ("blocks", _edit_blocks_hash),
    "eviction_count": ("eviction_count", _edit_eviction_count),
}


@pytest.mark.parametrize("case", sorted(_CPP_RAW_EDITS))
def test_changing_cpp_kv_state_moves_that_key(case):
    key, edit = _CPP_RAW_EDITS[case]
    sim = _advanced_sim(3, backend="cpp")
    _assert_kv_fixture_has_structure(sim)
    inst = sim.instances[0]
    original = inst.debug_kv_state
    untouched = original()
    edited = original()
    edit(edited)
    assert edited[key] != untouched[key], f"The {case} edit changed nothing in the raw state."
    before = _kv(sim)
    inst.debug_kv_state = lambda: _edited_raw(original, edit)
    after = _kv(sim)
    assert before[key] != after[key], f"A changed {case} did not move the kv {key!r}."
    assert {k: v for k, v in before.items() if k != key} == {k: v for k, v in after.items() if k != key}


@pytest.mark.parametrize("counter", ["queries", "hits"])
def test_changing_a_cpp_kv_counter_moves_that_key(counter):
    sim = _advanced_sim(3, backend="cpp")
    _assert_kv_fixture_has_structure(sim)
    inst = sim.instances[0]
    facts = _raw_kv_facts(inst)
    before = _kv(sim)
    counts = {"queries": facts["queries"], "hits": facts["hits"]}
    counts[counter] += 1
    sim.instances[0] = _CountersOverridden(inst, kv_queries=counts["queries"], kv_hits=counts["hits"])
    after = _kv(sim)
    assert after[counter] == facts[counter] + 1
    assert before[counter] != after[counter], f"A changed {counter} did not move the kv {counter!r}."
    assert {k: v for k, v in before.items() if k != counter} == {k: v for k, v in after.items() if k != counter}


def test_the_insertion_order_of_the_cpp_hash_map_and_held_map_is_not_state():
    sim = _advanced_sim(3, backend="cpp")
    _assert_kv_fixture_has_structure(sim)
    iid = max(
        range(len(sim.instances)),
        key=lambda index: len(sim.instances[index].debug_kv_state()["held"]),
    )
    inst = sim.instances[iid]
    original = inst.debug_kv_state
    raw = original()
    assert len(raw["held"]) > 1, "No instance holds more than one request, so held order is untested."
    assert list(raw["held"]) != sorted(raw["held"]) or list(raw["hash_map"]) != sorted(raw["hash_map"]), (
        "The raw maps are already in key order, so reversing them proves nothing."
    )
    before = _kv(sim, iid)

    def reordered():
        data = original()
        data["held"] = dict(reversed(list(data["held"].items())))
        data["hash_map"] = dict(reversed(list(data["hash_map"].items())))
        return data

    assert list(reordered()["held"]) != list(raw["held"]), "Reversing the held map is a no-op."
    inst.debug_kv_state = reordered
    assert _kv(sim, iid) == before


def test_the_step_fields_are_the_ones_the_cpp_engine_exposes():
    cpp = pytest.importorskip("srl._engine_cpp")
    exposed = {name for name in dir(cpp.CppStepStat) if isinstance(getattr(cpp.CppStepStat, name, None), property)}
    assert set(STEP_FIELDS) == exposed, (
        "StepStat and CppStepStat disagree on their fields "
        f"(only native: {sorted(set(STEP_FIELDS) - exposed)}, only C++: {sorted(exposed - set(STEP_FIELDS))}). "
        "Add the new field to both engines and to the digest tests."
    )


def _changed(value):
    """A value of the same type that differs, chosen by the field's current type."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, str):
        return value + "_x"
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 1.0
    raise AssertionError(f"No change is defined for {type(value).__name__}.")


@pytest.mark.parametrize("field", STEP_FIELDS)
def test_changing_one_step_row_field_moves_the_digest(field):
    sim = _advanced_sim(3)
    _assert_kv_fixture_has_structure(sim)
    inst = sim.instances[0]
    assert inst.step_stats, "The instance made no step rows."
    row = inst.step_stats[0]
    before = state_digest(sim)["instances"][0]
    old = getattr(row, field)
    setattr(row, field, _changed(old))
    assert getattr(row, field) != old, f"The change to {field} was a no-op."
    after = state_digest(sim)["instances"][0]
    assert after["n_step_stats"] == before["n_step_stats"]
    assert after["step_rows"] != before["step_rows"], f"A changed {field} did not move the step rows."


@pytest.mark.parametrize("backend", ["native", "cpp"])
def test_two_runs_of_one_config_digest_the_same_kv_and_step_rows(backend):
    first = _advanced_sim(3, backend=backend)
    _assert_kv_fixture_has_structure(first)
    one = state_digest(first)["instances"]
    two = state_digest(_advanced_sim(3, backend=backend))["instances"]
    assert one == two
    assert first.instances[0].n_step_stats > 0
    rows = one[0]["step_rows"]
    assert len(rows) == 64 and int(rows, 16) >= 0
    assert rows != hashlib.sha256(repr([]).encode()).hexdigest()
    assert one[0]["kv"]["queries"] > 0
