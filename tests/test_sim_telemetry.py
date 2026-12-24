"""Unit tests for the `SimTelemetry` class itself, isolated from `Simulator`."""

from __future__ import annotations

from srl.component.rollout.engine import PythonRolloutInstance, Request
from srl.cost.rollout import UnifiedRoofline
from srl.policy.base import StalenessPolicy
from srl.policy.psrl import PSRLPolicy
from srl.policy.verl import VerlPolicy
from srl.simulator import SimConfig, Simulator
from srl.telemetry.store import JsonlStore
from srl.telemetry.writer import SimTelemetry
from srl.workload.grouped import GroupedWorkload
from srl.workload.trace import RequestGroup


def _make_instance(kv_blocks: int = 1000) -> PythonRolloutInstance:
    cost = UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7)
    return PythonRolloutInstance(cost, token_budget=8192, kv_blocks=kv_blocks, block_size=16, instance_id=0)


def _make_request(rid: int = 0) -> Request:
    return Request(rid=rid, prompt_len=512, target_len=50, v_traj=0, group_id=0, admit_time=0.0)


def _workload(group_size: int) -> GroupedWorkload:
    """Eight cycling prompt groups of `group_size` responses each."""
    return GroupedWorkload.from_groups(
        [
            RequestGroup(group_id=gid, prompt_len=150, output_lens=tuple([64] * group_size))
            for gid in range(8)
        ]
    )


def _sim(
    policy: StalenessPolicy,
    store: JsonlStore | None = None,
    n_versions: int = 2,
    batch_size: int = 2,
    group_size: int = 2,
) -> Simulator:
    """Build a full `Simulator` for a real run, the way `test_policy_contract.py` and
    `test_kv_config.py` do, but parameterized on policy, store and workload shape so
    the buffer-stream tests can exercise PSRL and a policy without an inventory."""
    cfg = SimConfig(
        batch_size=batch_size,
        group_size=group_size,
        staleness_horizon=1,
        n_versions=n_versions,
        workload=_workload(group_size),
    )
    return Simulator(
        rollout_cost=UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7),
        policy=policy,
        cfg=cfg,
        store=store,
    )


class TestDisabledIsNoOp:
    def test_no_store_writes_nothing(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(None)
        inst = _make_instance()
        telemetry.emit_instance(inst)
        telemetry.flush_rollout_step(inst)
        telemetry.write_request("admit", 0.0, _make_request())
        telemetry.write_train(
            t=1.0, start=0.0, end=1.0, version=1, n_groups=1, group_size=1, n_reqs=1,
            total_tokens=10, train_time=1.0, peak_memory_bytes=123,
            training_tp=1, training_pp=1, training_dp=1, training_cp=1,
            micro_batch_size=1, schedule="1f1b", activation_recompute="none",
            sync_time=0.0, recompute_time=0.0,
            n_inflight=0, n_ready=0, n_pending=0, n_dropped_step=0,
        )
        assert not telemetry.enabled
        assert store.list_streams() == []  # store was never touched.
        assert not (tmp_path / "logs").exists() or list((tmp_path / "logs").iterdir()) == []

    def test_enabled_false_disables_even_with_a_real_store(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store, level="off")
        assert not telemetry.enabled
        telemetry.write_request("admit", 0.0, _make_request())
        telemetry.write_train(
            t=1.0, start=0.0, end=1.0, version=1, n_groups=1, group_size=1, n_reqs=1,
            total_tokens=10, train_time=1.0, peak_memory_bytes=123,
            training_tp=1, training_pp=1, training_dp=1, training_cp=1,
            micro_batch_size=1, schedule="1f1b", activation_recompute="none",
            sync_time=0.0, recompute_time=0.0,
            n_inflight=0, n_ready=0, n_pending=0, n_dropped_step=0,
        )
        assert list(store.iter("request")) == []
        assert list(store.iter("train")) == []


class TestWriteRouteDecision:
    def test_off_by_default_writes_nothing(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store)
        telemetry.write_route_decision(0.0, _make_request(), {"branch": "scored"})
        assert store.list_streams() == []

    def test_on_writes_the_trace_fields(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store, level="full")
        trace = {
            "branch": "imbalanced",
            "is_imbalanced": True,
            "imbalance_reason": "load_spread",
            "chosen_instance_id": 0,
            "previous_instance_id": 1,
            "candidates": [{"instance_id": 0, "kv_utilization": 0.1, "n_active": 2, "matched_tokens": 0}],
            "best_hit_instance_id": 1,
            "best_hit_tokens": 1600,
            "chosen_matched_tokens": 0,
        }
        telemetry.write_route_decision(3.5, _make_request(rid=7), trace)
        rows = list(store.iter("route_decision"))
        assert len(rows) == 1
        row = rows[0]
        assert row["t"] == 3.5
        assert row["rid"] == 7
        assert row["branch"] == "imbalanced"
        assert row["best_hit_tokens"] == 1600
        assert row["candidates"] == trace["candidates"]

    def test_disabled_telemetry_writes_nothing_even_if_requested(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store, level="off")
        telemetry.write_route_decision(0.0, _make_request(), {"branch": "scored"})
        assert store.list_streams() == []


class TestEnabledWritesRichRecords:
    def test_emit_instance_writes_aggregate_schema_only(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store)
        inst = _make_instance()
        inst.add_request(_make_request(), 0.0)
        telemetry.emit_instance(inst)
        rows = list(store.iter("instance/0"))
        assert len(rows) == 1
        row = rows[0]
        assert set(row) == {
            "t",
            "instance_id",
            "tp",
            "num_running_reqs",
            "num_waiting_reqs",
            "kv_cache_usage",
            "num_preemptions",
        }
        assert row["instance_id"] == 0
        assert row["num_waiting_reqs"] == 1
        assert row["num_running_reqs"] == 0
        assert row["kv_cache_usage"] == 0.0
        assert store.list_streams() == ["instance/0"]

    def test_emit_instance_deduplicates_identical_samples(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store)
        inst = _make_instance()
        telemetry.emit_instance(inst)
        telemetry.emit_instance(inst)  # nothing changed -> should be skipped.
        telemetry.emit_instance(inst)
        assert len(list(store.iter("instance/0"))) == 1

    def test_emit_instance_all_covers_every_instance(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store)
        instances = [_make_instance(), _make_instance()]
        instances[1].instance_id = 1
        telemetry.emit_instance_all(instances)
        assert len(list(store.iter("instance/0"))) == 1
        assert len(list(store.iter("instance/1"))) == 1

    def test_flush_rollout_step_only_emits_new_stats_since_last_flush(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store)
        inst = _make_instance()
        req = _make_request()
        inst.add_request(req, 0.0)
        inst.advance_one_event(0)  # prefill step -> appends one StepStat.

        telemetry.flush_rollout_step(inst)
        assert len(list(store.iter("rollout_step"))) == 1
        first = next(iter(store.iter("rollout_step")))
        assert first["n_running_after"] == 1
        assert first["n_waiting_after"] == 0

        telemetry.flush_rollout_step(inst)  # nothing new -> still 1.
        assert len(list(store.iter("rollout_step"))) == 1

        inst.advance_one_event(0)  # a decode step -> appends another StepStat.
        telemetry.flush_rollout_step(inst)
        assert len(list(store.iter("rollout_step"))) == 2

    def test_write_request_round_trips_request_fields(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store)
        req = _make_request(rid=7)
        req.instance_id = 0
        telemetry.write_request("admit", 1.5, req)
        rows = list(store.iter("request"))
        assert len(rows) == 1
        row = rows[0]
        assert row["t"] == 1.5
        assert row["event"] == "admit"
        assert row["rid"] == 7
        assert row["group_id"] == 0
        assert row["prompt_len"] == 512
        assert row["target_len"] == 50

    def test_write_train_computes_dt_from_start_and_end(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store)
        telemetry.write_train(
            t=3.0, start=2.0, end=3.0, version=1, n_groups=4, group_size=1, n_reqs=4,
            total_tokens=100, train_time=1.0, peak_memory_bytes=456,
            training_tp=2, training_pp=1, training_dp=2, training_cp=1,
            micro_batch_size=1, schedule="1f1b", activation_recompute="none",
            sync_time=0.0, recompute_time=0.0,
            n_inflight=5, n_ready=0, n_pending=0, n_dropped_step=0,
        )
        row = next(iter(store.iter("train")))
        assert row["dt"] == 1.0
        assert row["version"] == 1
        assert row["total_tokens"] == 100
        assert row["peak_memory_bytes"] == 456
        assert row["training_tp"] == 2
        assert row["training_dp"] == 2

    def test_close_delegates_to_store(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store)
        telemetry.write_request("admit", 0.0, _make_request())
        telemetry.close()
        # A closed store's write handles are gone, but iter() re-opens for reads.
        assert len(list(store.iter("request"))) == 1


class _QueueCounter:
    """A real instance that counts reads of the two engine queues."""

    def __init__(self, inner):
        self._inner = inner
        self.running_reads = 0
        self.waiting_reads = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    @property
    def running(self):
        self.running_reads += 1
        return self._inner.running

    @property
    def waiting(self):
        self.waiting_reads += 1
        return self._inner.waiting


class TestInstanceDetailStream:
    def test_detail_is_opt_in(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store, level="full")
        inst = _make_instance()
        inst.add_request(_make_request(), 0.0)
        telemetry.emit_instance(inst)
        rows = list(store.iter("instance_detail/0"))
        assert len(rows) == 1
        row = rows[0]
        assert set(row) == {"t", "instance_id", "running_len", "waiting_len"}
        assert row["running_len"] == {}
        assert row["waiting_len"] == {
            "0": {"generated": 0, "target_len": 50, "ctx": 512, "prefilled": 0, "num_aborts": 0}
        }

    def test_aggregate_only_never_reads_the_queues(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store)
        inst = _QueueCounter(_make_instance())
        inst.add_request(_make_request(), 0.0)
        telemetry.emit_instance(inst)
        assert (inst.running_reads, inst.waiting_reads) == (0, 0)
        assert len(list(store.iter("instance/0"))) == 1

    def test_detail_reads_each_queue_once(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store, level="full")
        inst = _QueueCounter(_make_instance())
        inst.add_request(_make_request(), 0.0)
        telemetry.emit_instance(inst)
        assert (inst.running_reads, inst.waiting_reads) == (1, 1)
        assert len(list(store.iter("instance_detail/0"))) == 1

    def test_batching_is_off_while_either_stream_is_written(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        assert SimTelemetry(store).instance_stream_suppressed(0) is False
        assert SimTelemetry(store, level="full").instance_stream_suppressed(0) is False

        aggregate_excluded = JsonlStore(tmp_path / "other", exclude=("instance",))
        assert SimTelemetry(aggregate_excluded).instance_stream_suppressed(0) is True
        detail_only = SimTelemetry(aggregate_excluded, level="full")
        assert detail_only.instance_stream_suppressed(0) is False


def test_buffer_stream_records_reserve_and_occupy(tmp_path):
    """The buffer stream exposes PSRL reserve/occupy state, which no other stream carries."""
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    sim = _sim(PSRLPolicy(), store=store, n_versions=2, batch_size=2, group_size=2)
    sim.run()
    store.close()

    rows = list(JsonlStore(tmp_path / "logs").iter("buffer"))
    assert rows, "buffer stream is empty."
    for row in rows:
        assert set(row) == {"t", "train_version", "rollout_version", "buffers"}, (
            f"Unexpected buffer-record keys: {set(row)!r}."
        )
        for buf in row["buffers"]:
            assert set(buf) == {
                "buffer_id",
                "ready_num_entries",
                "n_occupied",
                "n_reserved",
                "reserved_group_ids",
            }, f"Unexpected buffer entry keys: {set(buf)!r}."
            assert buf["n_reserved"] == len(buf["reserved_group_ids"]), (
                f"n_reserved {buf['n_reserved']!r} does not match reserved_group_ids length "
                f"{len(buf['reserved_group_ids'])!r}."
            )
    assert any(
        buf["n_reserved"] > 0 for row in rows for buf in row["buffers"]
    ), "No reservation was ever observed, so the stream cannot show a long tail holding an entry."
    assert any(
        buf["n_occupied"] > 0 for row in rows for buf in row["buffers"]
    ), "No occupancy was ever observed."


def test_buffer_stream_is_suppressible(tmp_path):
    """A store `exclude` must switch the stream off at the source like the other streams."""
    store = JsonlStore(tmp_path / "logs", overwrite=True, exclude=("buffer",))
    sim = _sim(PSRLPolicy(), store=store, n_versions=2, batch_size=2, group_size=2)
    sim.run()
    store.close()
    assert "buffer" not in JsonlStore(tmp_path / "logs").list_streams(), (
        "The buffer stream should have been suppressed but was written anyway."
    )


def test_buffer_stream_absent_for_a_policy_without_an_inventory(tmp_path):
    """A policy with no `inventory_snapshot` must not raise and must write no records."""
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    sim = _sim(VerlPolicy(), store=store, n_versions=2, batch_size=2, group_size=2)
    sim.run()
    store.close()
    assert "buffer" not in JsonlStore(tmp_path / "logs").list_streams(), (
        "The buffer stream should be absent for a policy without an inventory method."
    )
