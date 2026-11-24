"""Colocated rollout and training: one set of GPUs, handed back and forth every step."""

from __future__ import annotations

import pytest

from srl.cost.rollout import UnifiedRoofline
from srl.cost.training import FixedTrainingLatency, FixedTrainingMemory, TrainingCostModel
from srl.policy.psrl import PSRLPolicy
from srl.policy.verl_v1 import VerlV1Policy
from srl.simulator import SimConfig, Simulator
from srl.simulator.dynamic_parallel import DynamicParallelConfig
from srl.workload.distributions import uniform
from srl.workload.grouped import GroupedWorkload

# The default pytest run is the invariant set, so mark the module core.
pytestmark = pytest.mark.core

COST = UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7)


def _colocate_cfg(**overrides) -> SimConfig:
    kwargs = dict(
        batch_size=4,
        n_versions=4,
        n_instances=2,
        training_dp=2,
        workload=GroupedWorkload.from_lengths([128], uniform(64, 40, 200, seed=3)),
        colocate=True,
        rollout_to_train_time=0.7,
        train_to_rollout_time=0.4,
    )
    kwargs.update(overrides)
    return SimConfig(**kwargs)


def _colocate_sim(policy=None, store=None, backend="native", train_s=2.0, **overrides) -> Simulator:
    """A two-instance, two-GPU colocated run. `num_warmup_batches=2` keeps a second batch in flight."""
    return Simulator(
        rollout_cost=COST,
        training_cost=TrainingCostModel(FixedTrainingLatency(train_s), FixedTrainingMemory(0)),
        policy=policy or VerlV1Policy(num_warmup_batches=2.0),
        cfg=_colocate_cfg(**overrides),
        store=store,
        backend=backend,
    )


class TestRefusals:
    def test_rollout_and_training_must_hold_the_same_gpus(self):
        with pytest.raises(ValueError, match="same GPUs"):
            _colocate_sim(training_dp=1)

    def test_dynamic_parallel_cannot_be_colocated(self):
        with pytest.raises(ValueError, match="dynamic_parallel"):
            _colocate_cfg(
                dynamic_parallel=DynamicParallelConfig(tp_degrees=(1,), n_gpus=2, kv_blocks_per_tp={1: 1000})
            )

    def test_a_separate_weight_load_would_be_charged_twice(self):
        with pytest.raises(ValueError, match="weight_load_time"):
            _colocate_cfg(weight_load_time=1.0)

    def test_a_negative_handover_is_refused(self):
        with pytest.raises(ValueError, match="non-negative"):
            _colocate_cfg(rollout_to_train_time=-1.0)

    def test_handover_times_without_colocate_are_refused(self):
        with pytest.raises(ValueError, match="only apply under colocate"):
            _colocate_cfg(colocate=False)

    def test_a_strategy_forecasting_overlap_is_refused(self):
        with pytest.raises(ValueError, match="forecasts"):
            _colocate_sim(policy=PSRLPolicy(), routing_strategy="inventory_deadline")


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

    def test_default_is_disaggregate(self):
        from srl.cli.main import build_placement

        assert build_placement(self._compose().placement) == {"colocate": False}

    def test_colocate_needs_both_handover_times(self):
        from srl.cli.main import build_placement

        cfg = self._compose("placement.mode=colocate", "placement.rollout_to_train_s=1.5")
        with pytest.raises(ValueError, match="train_to_rollout_s"):
            build_placement(cfg.placement)

    def test_colocate_passes_both_times_through(self):
        from srl.cli.main import build_placement

        cfg = self._compose(
            "placement.mode=colocate", "placement.rollout_to_train_s=1.5", "placement.train_to_rollout_s=2.5"
        )
        assert build_placement(cfg.placement) == {
            "colocate": True,
            "rollout_to_train_time": 1.5,
            "train_to_rollout_time": 2.5,
        }

    def test_a_handover_time_under_disaggregate_is_refused(self):
        from srl.cli.main import build_placement

        cfg = self._compose("placement.rollout_to_train_s=1.5")
        with pytest.raises(ValueError, match="only applies"):
            build_placement(cfg.placement)

    def test_an_unknown_mode_is_refused(self):
        from srl.cli.main import build_placement

        with pytest.raises(ValueError, match="Unknown placement mode"):
            build_placement(self._compose("placement.mode=hybrid").placement)


from srl.policy.verl import VerlPolicy  # noqa: E402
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
        sim = _colocate_sim(policy=VerlV1Policy(num_warmup_batches=1.0), ingress_window_groups=4)
        admitted: list[int] = []
        original = sim._start_training

        def recording(batch):
            # Every admitted response not yet consumed, whether it is still generating or done.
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

    def test_the_deadline_is_both_handovers_around_train_and_sync(self):
        result = _colocate_sim(sync_time=0.3).run()
        for start, end in result.train_timestamps:
            assert end - start == pytest.approx(0.7 + 2.0 + 0.3 + 0.4)

    def test_training_takes_the_whole_fleet_and_keeps_every_token(self):
        sim = _colocate_sim()
        interrupted_per_step = []
        original = sim._start_training

        def checked(batch):
            residents = [req for inst in sim.instances for req in (*inst.running, *inst.waiting)]
            generated = {req.rid: req.generated for req in residents}
            queued_before = len(sim.router)
            original(batch)
            interrupted_per_step.append(len(residents))
            assert all(inst.n_active == 0 for inst in sim.instances), "Training must leave no resident."
            assert sim.router.awake == frozenset(), "Placement must be closed while training holds the GPUs."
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

    def test_placements_wait_for_publish_and_partials_go_first(self):
        sim = _colocate_sim()
        placements = _record_placements(sim)
        result = sim.run()
        windows = result.train_timestamps
        assert not any(_strictly_inside(t, windows) for t, _ in placements)
        for _, end in windows:
            at_publish = [partial for t, partial in placements if t == end]
            assert at_publish == sorted(at_publish, reverse=True), "Older-version partials are placed first."
        assert any(partial for _, partial in placements)

    def test_a_tool_call_returning_during_training_waits_for_publish(self):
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
                colocate=True,
                rollout_to_train_time=0.5,
                train_to_rollout_time=0.5,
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


from srl.telemetry.offline import OfflineWindow, offline_windows, overlap_s  # noqa: E402
from srl.telemetry.store import JsonlStore  # noqa: E402


class TestOfflineStream:
    def _run(self, tmp_path, **overrides):
        store = JsonlStore(tmp_path / "logs", overwrite=True)
        _colocate_sim(store=store, **overrides).run()
        store.close()
        return JsonlStore(tmp_path / "logs")

    def test_one_offline_row_per_colocated_step(self, tmp_path):
        store = self._run(tmp_path)
        train = sorted(store.iter("train"), key=lambda r: r["start"])
        windows = offline_windows(store)
        assert [(w.version, w.start, w.end) for w in windows] == [(r["version"], r["start"], r["end"]) for r in train]
        assert all(w.rollout_to_train_s == 0.7 and w.train_to_rollout_s == 0.4 for w in windows)
        assert sum(w.n_interrupted for w in windows) > 0
        assert all((w.n_interrupted == 0) == (w.reprefill_tokens == 0) for w in windows)

    def test_a_disaggregated_run_writes_none(self, tmp_path):
        store = self._run(tmp_path, colocate=False, rollout_to_train_time=0.0, train_to_rollout_time=0.0)
        assert offline_windows(store) == []

    def test_no_engine_step_runs_inside_an_offline_window(self, tmp_path):
        store = self._run(tmp_path)
        windows = offline_windows(store)
        rows = list(store.iter("rollout_step"))
        assert rows, "The run wrote no rollout_step rows, so no step can be checked."
        for row in rows:
            assert overlap_s(row["t"] - row["dt"], row["t"], windows) < 1e-9, f"Step {row!r} ran without GPUs."

    def test_overlap_sums_every_window_it_crosses(self):
        windows = [OfflineWindow(1, 2.0, 4.0, 0.0, 0.0, 0, 0), OfflineWindow(2, 6.0, 9.0, 0.0, 0.0, 0, 0)]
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

    def test_a_colocated_step_is_offline_not_weight_load(self, tmp_path):
        store = self._store(
            tmp_path,
            ("train", dict(t=10.0, start=0.0, end=10.0, dt=10.0, version=1, train_time=6.0, sync_time=1.0,
                           recompute_time=1.0)),
            ("offline", dict(t=10.0, start=0.0, end=10.0, version=1, rollout_to_train_time=1.0,
                             train_to_rollout_time=1.0, n_interrupted=2, reprefill_tokens=50)),
        )
        assert _paused_windows(store) == [(0.0, 10.0, "offline")]

    def test_a_disaggregated_remainder_is_still_weight_load(self, tmp_path):
        store = self._store(
            tmp_path,
            ("train", dict(t=12.0, start=0.0, end=12.0, dt=12.0, version=1, train_time=8.0, sync_time=1.0,
                           recompute_time=1.0)),
        )
        assert _paused_windows(store) == [(10.0, 12.0, "weight_load")]

    def test_a_gap_is_split_by_the_window_it_crosses(self):
        kinds = [p.kind for p in _label_gap(0.0, 10.0, [(2.0, 5.0, "offline")], attempt=0)]
        assert kinds == ["router_queue", "offline", "router_queue"]

    def test_a_full_colocated_run_reconstructs_and_decomposes(self, tmp_path):
        from diagnosis_fixtures import BLOCK_SIZE, _cost_model

        from srl.diagnosis.pricer import SoloPricer

        store = JsonlStore(tmp_path / "logs", overwrite=True)
        _colocate_sim(store=store, telemetry_level="full").run()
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
        _colocate_sim(
            store=store,
            telemetry_level="full",
            colocate=False,
            rollout_to_train_time=0.0,
            train_to_rollout_time=0.0,
        ).run()
        store.close()
        store = JsonlStore(tmp_path / "logs")
        timelines, _ = request_phases(store)
        assert timelines, "The fixture produced no request timelines."
        assert all(line.seconds_in("offline") == 0 for line in timelines.values()), (
            "A disaggregated run has no offline stream, so no request may be charged offline seconds."
        )
