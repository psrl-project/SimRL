from copy import deepcopy

import pytest

from srl.cost.rollout.program.capture import bucket, features
from srl.cost.rollout.program.lower.physical import axes
from srl.cost.rollout.program.replica_steps import joint_step, report_rounds
from srl.profiler.adapters.vllm.workload_routes import source_rows


def domain():
    return dict(tp=1, dp=2, ranks=[dict(rank=r, replica=r, members=[r]) for r in range(2)])


def test_two_independent_schedules_with_idle_participant():
    ranks = [
        dict(layout=[[100, 95, 1]], dispatch=["FULL", 1], dummy=False, dp_tokens=[1, 1]),
        dict(layout=[], dispatch=["FULL", 1], dummy=True, dp_tokens=[1, 1]),
    ]
    step = joint_step(ranks, domain())
    x = features(step)
    assert x[1:5] == ("decode", 2, 1, 1)
    assert bucket(x) != bucket(features(joint_step(ranks[::-1], domain())))
    assert axes("attention", x, 0) == (1, 1, "decode", 1, 101, 101)
    assert axes("attention", x, 1) == (1, 0, "idle", 0, 0, 0)
    assert axes("comm", x, 1) == (1, 0, "idle", 1, 1)
    report = report_rounds({"0": step}, {"0": [3, 4]}, domain(), features, [{"0": 4}, {"0": 5}])
    assert report["joint"]["decode"]["measured_gpu_ms"] == 5
    assert report["replicas"]["0"]["active_total"]["predicted_gpu_ms"] == 3
    assert "active_total" not in report["replicas"]["1"]
    assert report["replicas"]["1"]["idle"]["measured_gpu_ms"] == 5
    broken = deepcopy(ranks)
    broken[0]["dp_tokens"] = [1, 2]
    with pytest.raises(ValueError, match="token vector"):
        joint_step(broken, domain())


def test_logits_and_gather_prices_follow_local_completion_counts():
    steps = [
        dict(layout=[[0, p, 4]], dispatch=["NONE", 4], dummy=False)
        for p in (4, 5)
    ]
    x = features(joint_step(steps, domain()))
    assert axes("attention", x, 0) == axes("attention", x, 1)
    for rank, outputs in enumerate((1, 0)):
        assert axes("logits", x, rank) == (4, 1, "prefill", outputs)
        assert axes("comm-logits", x, rank) == (4, 1, "prefill", outputs, 4, 4)


def test_unpriced_round_withholds_joint_and_replica_totals():
    step = joint_step(
        [
            dict(layout=[[16, 12, 1]], dispatch=["FULL", 1], dummy=False),
            dict(layout=[], dispatch=["FULL", 1], dummy=True),
        ],
        domain(),
    )
    observed = [{"0": 3.0, "1": 5.0}, {"0": 4.0, "1": 6.0}]
    report = report_rounds({"0": step, "1": step}, {"0": [2.0, 4.0]}, domain(), features, observed)
    for row, subtotal in (
        (report["joint"]["total"], 4.0),
        (report["joint"]["decode"], 4.0),
        (report["replicas"]["0"]["active_total"], 2.0),
        (report["replicas"]["1"]["idle"], 4.0),
    ):
        assert row["steps"] == 2 and row["covered"] == 1
        assert row["predicted_gpu_ms"] is None and row["covered_gpu_ms"] == subtotal
        assert "relative_error_pct" not in row


def test_gathered_router_outputs_are_partitioned_by_source():
    import torch

    rows = torch.arange(10).reshape(5, 2)
    assert torch.equal(source_rows(rows, [2, 3], 1), rows[2:])
    assert torch.equal(source_rows(rows[:2], [2, 3], 0), rows[:2])
    with pytest.raises(ValueError, match="Router tokens"):
        source_rows(rows[:1], [2, 3], 0)
