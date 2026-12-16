"""Shared GPUs: training takes some or all of rollout's budget, and the coordinator times the swap."""

from __future__ import annotations

import pytest

from srl.component.coordinator import LifecycleCost
from srl.cost.rollout import UnifiedRoofline
from srl.cost.training import FixedTrainingLatency, FixedTrainingMemory, TrainingCostModel
from srl.policy.psrl import PSRLPolicy
from srl.policy.verl import VerlPolicy
from srl.policy.verl_v1 import VerlV1Policy
from srl.simulator import SimConfig, Simulator
from srl.workload.distributions import uniform
from srl.workload.grouped import GroupedWorkload

# The default pytest run is the invariant set, so mark the module core.
pytestmark = pytest.mark.core

COST = UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7)

_HANDOVER = LifecycleCost(rollout_sleep_s=0.7, rollout_wake_s=0.4)


def _cfg(**overrides) -> SimConfig:
    kwargs = dict(
        batch_size=4,
        n_versions=4,
        n_instances=2,
        training_dp=2,
        workload=GroupedWorkload.from_lengths([128], uniform(64, 40, 200, seed=3)),
        shared_gpus=2,
        lifecycle_cost=_HANDOVER,
    )
    kwargs.update(overrides)
    return SimConfig(**kwargs)


def _colocated_sim(policy=None, store=None, backend="native", train_s=2.0, cfg=None, **overrides) -> Simulator:
    """A two-instance, two-GPU fully colocated run."""
    return Simulator(
        rollout_cost=COST,
        training_cost=TrainingCostModel(FixedTrainingLatency(train_s), FixedTrainingMemory(0)),
        policy=policy or VerlV1Policy(num_warmup_batches=2.0),
        cfg=cfg if cfg is not None else _cfg(**overrides),
        store=store,
        backend=backend,
    )


class TestRefusals:
    def test_shared_gpus_cannot_exceed_what_either_side_has(self):
        # Two rollout GPUs, but a training world size of one.
        with pytest.raises(ValueError, match="exceeds"):
            _colocated_sim(training_dp=1)

    def test_a_negative_shared_budget_is_refused(self):
        with pytest.raises(ValueError, match="non-negative"):
            _cfg(shared_gpus=-1)

    def test_a_strategy_forecasting_overlap_is_refused_under_full_overlap(self):
        with pytest.raises(ValueError, match="forecasts"):
            _colocated_sim(policy=PSRLPolicy(), routing_strategy="inventory_deadline")

    def test_a_strategy_forecasting_overlap_is_allowed_under_hybrid(self):
        """Under a partial overlap rollout really does keep running, so the forecast is correct."""
        sim = Simulator(
            rollout_cost=COST,
            training_cost=TrainingCostModel(FixedTrainingLatency(1.0), FixedTrainingMemory(0)),
            policy=PSRLPolicy(),
            cfg=_cfg(
                n_instances=4,
                shared_gpus=2,
                n_versions=1,
                routing_strategy="inventory_deadline",
            ),
            backend="native",
        )
        assert sim.coordinator.assignment.conflicts_of(sim.coordinator.assignment.training_roles[0])


class TestHydraPlacement:
    def _compose(self, *overrides):
        from pathlib import Path

        from hydra import compose, initialize_config_dir

        import srl.config
        from srl.config import register_configs

        register_configs()
        config_dir = str(Path(srl.config.__file__).parent / "defaults")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            return compose(config_name="simulate", overrides=list(overrides))

    def test_default_is_disaggregated(self):
        from srl.cli.main import build_placement

        assert build_placement(self._compose().placement) == {"shared_gpus": 0}

    def test_the_shared_budget_passes_through(self):
        from srl.cli.main import build_placement

        cfg = self._compose("placement.shared_gpus=4")
        assert build_placement(cfg.placement) == {"shared_gpus": 4}

    def test_lifecycle_costs_pass_through(self):
        from srl.cli.main import build_lifecycle

        cfg = self._compose(
            "lifecycle.rollout_sleep_s=1.5",
            "lifecycle.rollout_wake_s=2.5",
            "lifecycle.training_sleep_s=0.5",
            "lifecycle.training_wake_s=0.25",
        )
        cost = build_lifecycle(cfg.lifecycle)
        assert (cost.rollout_sleep_s, cost.rollout_wake_s) == (1.5, 2.5)
        assert (cost.training_sleep_s, cost.training_wake_s) == (0.5, 0.25)


from srl.workload.agentic import AgenticGroup, AgenticTrajectory, AgenticWorkload, ToolTurn  # noqa: E402


def _record_placements(sim) -> list[tuple[float, bool]]:
    """`(time, was_partial)` for every placement the run commits, in order."""
    placements: list[tuple[float, bool]] = []
    original = sim._commit_router_placement

    def recording(req, instance_id, decision_trace=None):
        placements.append((sim.t, req.generated > 0))
        original(req, instance_id, decision_trace)

    sim._commit_router_placement = recording
    return placements


def _strictly_inside(t: float, windows) -> bool:
    return any(start + 1e-9 < t < end - 1e-9 for start, end in windows)


class TestTrainingCycle:
    def test_staleness_zero_is_classic_colocate(self):
        """One batch admitted per publish: it is complete before training, so nothing is ever cut off.

        What makes the claim non-vacuous is the invariant checked below: one admitted batch at
        every takeover. The ingress window only sets that up.
        """
        sim = _colocated_sim(policy=VerlV1Policy(num_warmup_batches=1.0), ingress_window_groups=4)
        admitted: list[int] = []
        original = sim._start_training

        def recording(batch):
            admitted.append(
                len(sim.inv.inflight)
                + len(sim.inv.ready)
                + sum(len(group) for group in sim.inv.pending.values())
            )
            original(batch)

        sim._start_training = recording
        result = sim.run()
        assert not result.livelocked and result.versions_done == 4
        assert admitted, "Training must start at least once."
        assert max(admitted) <= sim.cfg.batch_size * sim.cfg.group_size, (
            "At most one batch may be admitted when training takes over."
        )
        assert all(req.num_aborts == 0 for req in result.consumed)

    def test_the_train_row_is_the_step_alone(self):
        """The handovers belong to the transition rows. The train row is pure training work."""
        result = _colocated_sim(sync_time=0.3).run()
        for start, end in result.train_timestamps:
            assert end - start == pytest.approx(2.0 + 0.3)

    def test_training_waits_for_rollout_to_release_the_gpus(self):
        sim = _colocated_sim()
        takes: list[float] = []
        begins: list[float] = []
        original_request = sim._start_training
        original_begin = sim._begin_training_step

        def request(batch):
            takes.append(sim.t)
            original_request(batch)

        def begin():
            begins.append(sim.t)
            original_begin()

        sim._start_training = request
        sim._begin_training_step = begin
        sim.run()
        assert takes and begins, "Training must start at least once."
        # Training began at the coordinator's wake completion, `rollout_sleep_s` after the take.
        assert begins[0] - takes[0] == pytest.approx(0.7)

    def test_training_takes_the_whole_fleet_and_keeps_every_token(self):
        sim = _colocated_sim()
        interrupted_per_step = []
        original = sim._start_training

        def checked(batch):
            residents = [req for inst in sim.instances for req in (*inst.running, *inst.waiting)]
            generated = {req.rid: req.generated for req in residents}
            queued_before = len(sim.router)
            original(batch)
            interrupted_per_step.append(len(residents))
            assert all(inst.n_active == 0 for inst in sim.instances), "Training must leave no resident."
            assert sim.coordinator.placement.rollout_roles() == frozenset(), (
                "No rollout instance may serve while training holds every GPU."
            )
            assert len(sim.router) == queued_before + len(residents)
            for req in residents:
                assert req.generated == generated[req.rid] and req.prefilled == 0

        sim._start_training = checked
        result = sim.run()
        assert not result.livelocked
        assert sum(interrupted_per_step) > 0, "A second batch in flight must be interrupted at least once."
        partial = [req for req in result.consumed if req.num_aborts > 0]
        assert partial and all(req.reprefill_tokens > 0 for req in partial)
        assert any(req.v_max > req.v_min for req in partial), "A partial must finish on the new weights."

    def test_placements_wait_for_the_wake_and_partials_go_first(self, tmp_path):
        from srl.telemetry.offline import training_windows
        from srl.telemetry.store import JsonlStore

        store = JsonlStore(tmp_path / "logs", overwrite=True)
        sim = _colocated_sim(store=store)
        placements = _record_placements(sim)
        sim.run()
        store.close()
        windows = [(w.take, w.rollout_ready) for w in training_windows(JsonlStore(tmp_path / "logs"))]
        assert windows
        assert not any(_strictly_inside(t, windows) for t, _ in placements)
        assert any(partial for _, partial in placements)

    def test_a_tool_call_returning_during_training_waits_for_the_wake(self):
        trajectory = AgenticTrajectory(
            first_gen_len=20,
            turns=(ToolTurn(tool_tokens=4, tool_latency=1.0, next_gen_len=20),) * 3,
        )
        # One admitted group parks longer than it takes another to finish, so its call returns mid-step.
        lagging = AgenticTrajectory(
            first_gen_len=20,
            turns=(
                ToolTurn(tool_tokens=4, tool_latency=3.0, next_gen_len=20),
                ToolTurn(tool_tokens=4, tool_latency=1.0, next_gen_len=20),
                ToolTurn(tool_tokens=4, tool_latency=1.0, next_gen_len=20),
            ),
        )
        groups = [AgenticGroup(group_id=g, prompt_len=32, trajectories=(trajectory, trajectory)) for g in range(8)]
        groups[0] = AgenticGroup(group_id=0, prompt_len=32, trajectories=(lagging, lagging))
        sim = Simulator(
            rollout_cost=COST,
            training_cost=TrainingCostModel(FixedTrainingLatency(5.0), FixedTrainingMemory(0)),
            policy=VerlPolicy(staleness_threshold=2.0),
            cfg=SimConfig(
                batch_size=1,
                group_size=2,
                n_versions=3,
                agentic_workload=AgenticWorkload.from_groups(groups),
                workload=GroupedWorkload.from_lengths([32], [1]),
                ingress_window_groups=4,
                shared_gpus=1,
                lifecycle_cost=LifecycleCost(rollout_sleep_s=0.5, rollout_wake_s=0.5),
            ),
        )
        placements = _record_placements(sim)
        returns: list[float] = []
        original = sim._resume_from_tool_call

        def recording(t_event):
            returns.append(t_event)
            original(t_event)

        sim._resume_from_tool_call = recording
        result = sim.run()
        windows = result.train_timestamps
        assert not result.livelocked
        assert any(_strictly_inside(t, windows) for t in returns), "The scenario must return a tool call mid-step."
        assert not any(_strictly_inside(t, windows) for t, _ in placements)


class TestHybrid:
    """Four instances, two of them sharing their GPUs with training."""

    def _colocated_sim(self, store=None, **overrides) -> Simulator:
        # One warmup batch, so rollout really serves between steps and its offline windows close.
        cfg = _cfg(n_instances=4, shared_gpus=2, **overrides)
        return _colocated_sim(
            cfg=cfg,
            store=store,
            policy=VerlV1Policy(num_warmup_batches=1.0),
        )

    def test_only_the_shared_instances_sleep(self):
        sim = self._colocated_sim()
        observed: list[tuple[int, ...]] = []
        original = sim._start_training

        def recording(batch):
            original(batch)
            observed.append(
                tuple(sorted(role.index for role in sim.coordinator.placement.rollout_roles()))
            )

        sim._start_training = recording
        sim.run()
        assert observed
        assert all(awake == (2, 3) for awake in observed), observed

    def test_the_unshared_instances_keep_serving_through_the_step(self):
        import tempfile

        from srl.telemetry.offline import offline_windows, training_windows
        from srl.telemetry.store import JsonlStore

        path = tempfile.mkdtemp()
        store = JsonlStore(path, overwrite=True)
        self._colocated_sim(store=store).run()
        store.close()
        store = JsonlStore(path)
        windows = [(w.take, w.rollout_ready) for w in training_windows(store)]
        assert windows
        by_instance: dict[int, list[float]] = {}
        for row in store.iter("rollout_step"):
            by_instance.setdefault(row["instance_id"], []).append(row["t"])
        for iid in (2, 3):
            assert any(any(t0 < t < t1 for t0, t1 in windows) for t in by_instance.get(iid, [])), (
                f"Instance {iid} must keep generating while training holds the other two."
            )
        offline = offline_windows(store)
        assert {window.instance_id for window in offline} <= {0, 1}

    def test_offline_windows_exist_only_for_the_shared_instances(self, tmp_path):
        from srl.telemetry.offline import offline_windows
        from srl.telemetry.store import JsonlStore

        store = JsonlStore(tmp_path / "logs", overwrite=True)
        self._colocated_sim(store=store).run()
        store.close()
        store = JsonlStore(tmp_path / "logs")
        windows = offline_windows(store)
        # With both unshared instances still feeding the trainer, the shared pair never
        # gets a window in which it could serve, so its offline stretch is contiguous.
        assert {window.instance_id for window in windows} == {0, 1}
        assert all(window.end > window.start for window in windows)


from srl.telemetry.offline import OfflineWindow, offline_windows, overlap_s  # noqa: E402
from srl.telemetry.store import JsonlStore  # noqa: E402


class TestOfflineStream:
    def _run(self, tmp_path, **overrides):
        store = JsonlStore(tmp_path / "logs", overwrite=True)
        _colocated_sim(store=store, **overrides).run()
        store.close()
        return JsonlStore(tmp_path / "logs")

    def test_one_offline_window_per_instance_per_step(self, tmp_path):
        from srl.telemetry.offline import training_windows

        store = self._run(tmp_path)
        steps = training_windows(store)
        windows = offline_windows(store)
        for iid in (0, 1):
            mine = sorted((w for w in windows if w.instance_id == iid), key=lambda w: w.start)
            assert [(w.start, w.end) for w in mine] == pytest.approx(
                [(s.take, s.rollout_ready) for s in steps]
            )

    def test_a_disaggregated_run_writes_none(self, tmp_path):
        store = self._run(tmp_path, shared_gpus=0, lifecycle_cost=LifecycleCost())
        assert offline_windows(store) == []

    def test_no_engine_step_runs_inside_an_offline_window(self, tmp_path):
        store = self._run(tmp_path)
        windows = offline_windows(store)
        rows = list(store.iter("rollout_step"))
        assert rows, "The run wrote no rollout_step rows, so no step can be checked."
        for row in rows:
            mine = [w for w in windows if w.instance_id == row["instance_id"]]
            assert overlap_s(row["t"] - row["dt"], row["t"], mine) < 1e-9, f"Step {row!r} ran without GPUs."

    def test_overlap_sums_every_window_it_crosses(self):
        windows = [OfflineWindow(1, 2.0, 4.0), OfflineWindow(2, 6.0, 9.0)]
        assert overlap_s(0.0, 10.0, windows) == pytest.approx(5.0)
        assert overlap_s(3.0, 7.0, windows) == pytest.approx(2.0)
        assert overlap_s(4.0, 6.0, windows) == 0.0


from srl.diagnosis.critical_path import decompose  # noqa: E402
from srl.diagnosis.timeline import _label_gap, _paused_windows, request_phases  # noqa: E402


class TestDiagnosis:
    def _store(self, tmp_path, *rows):
        store = JsonlStore(tmp_path / "logs", overwrite=True)
        for stream, row in rows:
            store.write(stream, **row)
        store.close()
        return JsonlStore(tmp_path / "logs")

    def test_a_sleeping_instance_is_offline_not_weight_load(self, tmp_path):
        store = self._store(
            tmp_path,
            ("lifecycle", dict(t=0.0, resource="rollout:0", role="rollout", instance_id=0, state="sleeping")),
            ("lifecycle", dict(t=10.0, resource="rollout:0", role="rollout", instance_id=0, state="awake")),
        )
        assert _paused_windows(store) == {0: [(0.0, 10.0, "offline")]}

    def test_an_awake_instance_paused_for_weights_is_weight_load(self, tmp_path):
        store = self._store(
            tmp_path,
            (
                "transition",
                dict(
                    t=10.0,
                    version=1,
                    reason="publish",
                    weight_load=["rollout:3"],
                    weight_load_until=12.0,
                ),
            ),
        )
        assert _paused_windows(store) == {3: [(10.0, 12.0, "weight_load")]}

    def test_a_gap_is_split_by_the_window_it_crosses(self):
        kinds = [p.kind for p in _label_gap(0.0, 10.0, [(2.0, 5.0, "offline")], attempt=0)]
        assert kinds == ["router_queue", "offline", "router_queue"]

    def test_a_full_colocated_run_reconstructs_and_decomposes(self, tmp_path):
        from diagnosis_fixtures import BLOCK_SIZE, _cost_model

        from srl.diagnosis.pricer import SoloPricer

        store = JsonlStore(tmp_path / "logs", overwrite=True)
        _colocated_sim(store=store, telemetry_level="full").run()
        store.close()
        store = JsonlStore(tmp_path / "logs")
        timelines, checks = request_phases(store)
        assert all(check.ok for check in checks), [c for c in checks if not c.ok]
        assert any(line.seconds_in("offline") > 0 for line in timelines.values())
        pricer = SoloPricer({1: _cost_model()}, BLOCK_SIZE)
        for line in timelines.values():
            parts = decompose(line, pricer, {0: 1, 1: 1})
            assert parts.offline_seconds == pytest.approx(line.seconds_in("offline"))
            assert sum(parts.shares().values()) == pytest.approx(1.0)

    def test_a_disaggregated_run_reconstructs_zero_offline_seconds(self, tmp_path):
        store = JsonlStore(tmp_path / "logs", overwrite=True)
        _colocated_sim(
            store=store,
            telemetry_level="full",
            shared_gpus=0,
            lifecycle_cost=LifecycleCost(),
        ).run()
        store.close()
        store = JsonlStore(tmp_path / "logs")
        timelines, _ = request_phases(store)
        assert timelines, "The fixture produced no request timelines."
        assert all(line.seconds_in("offline") == 0 for line in timelines.values()), (
            "A disaggregated run has no offline windows, so no request may be charged offline seconds."
        )
