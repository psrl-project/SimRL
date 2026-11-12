"""The readers and probes that explain an agentic run, checked against streams and counters they did not read."""

from __future__ import annotations

import collections
import importlib.util
import sys
from pathlib import Path

import pytest
from test_agentic_session_scheduler import _agentic_sim
from test_diagnosis_agentic import _plan

import srl.diagnosis.probes  # noqa: F401  (registers the promoted probes)
from srl.diagnosis.readers import READER_REGISTRY, run_readers
from srl.telemetry.probe import PROBE_REGISTRY, attach_probes, build_probe
from srl.telemetry.store import JsonlStore

ROOT = Path(__file__).resolve().parents[1]

PROMOTED_READERS = (
    "resume_cache",
    "instance_load",
    "residency",
    "kv_pool",
    "kv_edge",
    "kv_near_full",
    "session_tick",
    "session_release",
)
PROBES = ("session_hung", "session_capacity")


def _load_diagnose():
    path = ROOT / "workflow" / "analysis" / "scripts" / "diagnose.py"
    spec = importlib.util.spec_from_file_location("diagnose_script_agentic_readers", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["diagnose_script_agentic_readers"] = module
    spec.loader.exec_module(module)
    return module


diagnose = _load_diagnose()


def _run(tmp_path: Path, scheduler: str, probes: tuple[str, ...]):
    """Eight trajectories of six tool calls on three instances whose KV is too small to hold them all."""
    trace_dir = tmp_path / scheduler / "logs"
    store = JsonlStore(trace_dir, overwrite=True)
    args = {"check_interval_in_ms": 40.0, "buffer_per_session": 20} if scheduler == "thunder_agent" else {}
    sim = _agentic_sim(
        [_plan(30 + 11 * i, 0.3 + 0.17 * i) for i in range(8)],
        n_instances=3,
        kv_blocks=60,
        store=store,
        log_telemetry=True,
        log_instance_detail=True,
        log_agent_turns=True,
        session_scheduler=scheduler,
        session_scheduler_args=args,
    )
    if probes:
        attach_probes(sim, [build_probe(name) for name in probes])
    sim.run()
    store.close()
    return sim, trace_dir


@pytest.fixture(scope="module")
def thunder(tmp_path_factory):
    sim, trace_dir = _run(tmp_path_factory.mktemp("readers"), "thunder_agent", PROBES)
    ctx = diagnose.context(sim, trace_dir)
    return sim, trace_dir, ctx, run_readers(ctx, PROMOTED_READERS)


@pytest.fixture(scope="module")
def passthrough(tmp_path_factory):
    sim, trace_dir = _run(tmp_path_factory.mktemp("readers"), "passthrough", ())
    ctx = diagnose.context(sim, trace_dir)
    return sim, trace_dir, ctx, run_readers(ctx, PROMOTED_READERS)


def _rows(trace_dir: Path, stream: str, event: str | None = None) -> list[dict]:
    return [r for r in JsonlStore(trace_dir).iter(stream) if event is None or r["event"] == event]


def test_every_promoted_name_is_registered_once_and_none_is_a_default_reader():
    from srl.diagnosis.readers import DEFAULT_READERS

    assert set(PROMOTED_READERS) <= set(READER_REGISTRY)
    assert not set(PROMOTED_READERS) & set(DEFAULT_READERS)
    assert set(PROBES) <= set(PROBE_REGISTRY)


def test_all_readers_run_on_a_scheduled_run_and_pass_their_own_checks(thunder):
    _, _, _, run = thunder
    assert sorted(run.ran) == sorted(PROMOTED_READERS), run.skipped
    assert all(check.ok for check in run.checks), [c for c in run.checks if not c.ok]


def test_the_probe_readers_are_skipped_with_a_reason_when_the_probe_was_not_attached(passthrough):
    _, _, _, run = passthrough
    assert set(run.skipped) == {"kv_edge", "kv_near_full", "session_tick", "session_release"}
    assert all("probe/session_" in reason for reason in run.skipped.values())
    assert {"resume_cache", "instance_load", "residency", "kv_pool"} <= set(run.ran)


def test_the_hung_probe_names_exactly_the_sessions_the_scheduler_held(thunder):
    sim, trace_dir, _, _ = thunder
    held = {rid for r in _rows(trace_dir, "probe/session_hung") for rid in r["hung_rids"]}
    held_by_hold_rows = {r["rid"] for r in _rows(trace_dir, "request", "hold")}
    assert held and held == held_by_hold_rows


def test_the_capacity_probe_only_calls_a_held_session_fitting_and_agrees_with_the_scheduler_totals(thunder):
    sim, trace_dir, _, _ = thunder
    rows = _rows(trace_dir, "probe/session_capacity")
    assert rows and all(set(r["fit_rids"]) <= set(r["hung_rids"]) for r in rows)
    assert rows[-1]["hangs_total"] <= sim._session_hangs
    assert [r["hangs_total"] for r in rows] == sorted(r["hangs_total"] for r in rows)


def test_resume_cache_counts_the_resume_rows_of_the_request_stream(thunder):
    _, trace_dir, _, run = thunder
    section = run.sections["resume_cache"]
    resumed = len(_rows(trace_dir, "request", "resume"))
    assert section["n_resumed_turns"] == resumed > 0
    summed = sum(v["n"] for v in section["by_instance_parked_on"].values())
    assert summed == resumed
    assert all(0.0 <= v["mean_cached"] <= 1.0 for v in section["by_instance_parked_on"].values())


def test_instance_load_accounts_for_every_admit_and_every_computed_prefill_token(thunder):
    _, trace_dir, _, run = thunder
    per_instance = run.sections["instance_load"]["per_instance"]
    placed = [r for r in _rows(trace_dir, "request", "admit") if r["instance_id"] is not None]
    assert placed and sum(row["pinned_rids"] for row in per_instance) == len(placed)
    computed = sum(r["n_prefill_computed"] for r in JsonlStore(trace_dir).iter("rollout_step"))
    assert sum(row["computed_prefill"] for row in per_instance) == computed


def test_residency_splits_every_trajectory_into_consumed_or_not(thunder):
    _, trace_dir, _, run = thunder
    rids = run.sections["residency"]["rids"]
    assert rids["consumed"] + rids["unconsumed"] == len(_rows(trace_dir, "request", "admit"))
    assert 0.0 <= run.sections["residency"]["running_kv_share_unconsumed"] <= 1.0


def test_kv_pool_never_reports_running_contexts_filling_more_than_the_pool(thunder):
    _, _, _, run = thunder
    share = run.sections["kv_pool"]["all_time"]["running_share_of_pool"]
    assert 0.0 < share <= 1.0


def test_kv_edge_and_near_full_each_cover_the_same_instance_time(thunder):
    _, _, _, run = thunder
    edge = sum(run.sections["kv_edge"]["fleet_seconds_by_usage_bin"].values())
    near = run.sections["kv_near_full"]
    covered = sum(near["seconds"].values())
    assert covered == pytest.approx(edge, rel=1e-9) and covered > 0


def test_every_hang_second_the_probe_sees_is_a_hang_second_of_the_reconstruction(thunder):
    _, _, ctx, run = thunder
    reconstructed = sum(p.duration for tl in ctx.timelines.values() for p in tl.phases if p.kind == "hang")
    seen = run.sections["session_tick"]["total_hang_s"]
    assert reconstructed > 0
    assert seen == pytest.approx(reconstructed, rel=0.05)


def test_release_sessions_equal_the_scheduler_continues(thunder):
    sim, _, _, run = thunder
    section = run.sections["session_release"]
    assert section["sessions_released"] == sim._session_continues > 0
    assert section["mean_per_instance_cohort"] >= 1.0
    sizes = collections.Counter()
    for size, count in section["per_instance_cohort_histogram"].items():
        sizes[int(size)] += count
    assert sum(size * count for size, count in sizes.items()) == section["sessions_released"]


def test_near_full_seconds_are_the_edge_reader_seconds_at_or_above_point_nine(thunder):
    _, _, _, run = thunder
    bins = run.sections["kv_edge"]["fleet_seconds_by_usage_bin"]
    near = sum(v for k, v in bins.items() if k != "<0.9")
    held = run.sections["kv_near_full"]["seconds"]
    assert held["near_held"] + held["near_free"] == pytest.approx(near, rel=1e-9)


class _Probe:
    """A store holding only a `probe/session_hung` stream."""

    def __init__(self, records):
        self.records = records

    def iter(self, stream):
        return iter(self.records)


def test_a_release_of_three_sessions_on_one_instance_is_one_cohort_of_three():
    def rec(t, held):
        return {"t": t, "hung_rids": [r for r, _ in held], "hung_instance": [i for _, i in held]}

    records = [rec(1.0, [(1, 0), (2, 0), (3, 0), (4, 1)]), rec(2.0, [(4, 1)]), rec(3.0, [])]
    ctx = type("Ctx", (), {"store": _Probe(records)})()
    section = READER_REGISTRY["session_release"]().read(ctx)["session_release"]
    assert section["sessions_released"] == 4
    assert section["per_instance_cohort_histogram"] == {"3": 1, "1": 1}
    assert section["share_in_cohorts_of_3_plus"] == 0.75
