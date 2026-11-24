"""Fleet summary: stragglers, the tail, and per-instance imbalance.

Read from the `instance`/`rollout_step` streams alone, no reconstruction.
"""

import pytest
from diagnosis_fixtures import run_mixed

from srl.telemetry.brief.fleet import fleet_summary
from srl.telemetry.store import JsonlStore

pytestmark = pytest.mark.core


def _two_instance_store(tmp_path, second_last_active):
    """Instance 0 ends at `t=10.0`. Instance 1 ends at `second_last_active`.

    With exactly two instances, `statistics.median` returns their average, so
    instance 1's `excess_s` is `(second_last_active - 10.0) / 2`, not
    `second_last_active` minus instance 0's own `last_active`.
    """
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    store.write("rollout_step", t=10.0, dt=10.0, instance_id=0, n_tokens=100)
    store.write("rollout_step", t=second_last_active, dt=10.0, instance_id=1, n_tokens=100)
    store.close()
    return JsonlStore(tmp_path / "logs")


def test_imbalance_covers_every_instance_that_ran(tmp_path):
    store = run_mixed(tmp_path)
    summary = fleet_summary(store, straggler_s=5.0)
    assert set(summary["imbalance"]) == {"0"}
    assert summary["imbalance"]["0"]["busy_s"] > 0.0
    assert summary["imbalance"]["0"]["tokens"] > 0


def test_a_single_instance_run_has_no_stragglers_and_zero_tail(tmp_path):
    store = run_mixed(tmp_path)
    summary = fleet_summary(store, straggler_s=5.0)
    assert summary["stragglers"] == []
    assert summary["tail_s"] == 0.0


def test_an_instance_more_than_straggler_s_past_the_median_is_a_straggler(tmp_path):
    store = _two_instance_store(tmp_path, second_last_active=20.2)
    summary = fleet_summary(store, straggler_s=5.0)
    assert {s["instance_id"] for s in summary["stragglers"]} == {1}
    assert summary["stragglers"][0]["excess_s"] == 5.1
    assert summary["tail_s"] == 10.2


def test_an_instance_exactly_straggler_s_past_the_median_is_not_a_straggler(tmp_path):
    store = _two_instance_store(tmp_path, second_last_active=20.0)
    summary = fleet_summary(store, straggler_s=5.0)
    assert summary["stragglers"] == []
