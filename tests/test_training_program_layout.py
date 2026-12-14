"""Validate the same layout contract in the simulator and the native training adapter."""

from dataclasses import replace

import pytest

from srl.cost.training.base import TrainingParallelism, TrainingWorkload
from srl.cost.training.layout import MicrobatchLayout, RankLayout
from srl.cost.training.megatron.program.layout import StepLayout, role


def _case(packing="bshd"):
    config = dict(packing=packing, tp=2, dp=2, ep=1, optimizer="distributed_adam", alignment=8, seq_length=256)
    mesh = TrainingParallelism(tp=2, dp=2)
    workload = TrainingWorkload((7, 9, 5, 6, 3, 12, 18, 1), 2)
    return config, mesh, workload


def test_collator_and_simulator_share_physical_ownership():
    config, mesh, workload = _case()
    replicas = (0, 1, 0, 1)
    layout = StepLayout.from_workload(workload, mesh, config, replicas)
    assert [m["token_rows"] for m in layout.column(1)] == [48] * 4, "Padded rows must include both sequences."
    assert layout.column(0)[2]["lengths"] == [7, 9], "The two TP ranks of replica zero must agree."
    assert layout.column(0)[1]["samples"] == [2, 3], "Each physical sample must have one replica."
    assert StepLayout.bind(layout.ranks, config, replicas) == layout, "The native representation must round trip."
    packed = StepLayout.from_workload(workload, mesh, dict(config, packing="thd"), replicas)
    assert [m["token_rows"] for m in packed.column(0)] == [24, 16, 24, 16], "Keep independent packed row sizes."
    assert packed.column(1)[1]["attention_lengths"] == [24, 8], "Attention segments must keep pack boundaries."


def test_explicit_layout_and_role():
    cfg, mesh, _ = _case("thd")
    ranks = [RankLayout(i, i % 2, 0, "thd", (MicrobatchLayout((3, 11), (8, 16), 24),)) for i in range(4)]
    work = TrainingWorkload.from_rank_layouts(ranks, 1)
    bound = StepLayout.from_workload(work, mesh, cfg, (0, 0, 1, 1))
    assert bound.count == 1 and role(0, 1) == "single", "A single microbatch owns both boundary roles."
    assert [role(i, 4) for i in range(4)] == ["first", "middle", "middle", "last"], "Invalid accumulation roles."
    with pytest.raises(ValueError):
        StepLayout.from_workload(replace(work, recompute="selective"), mesh, cfg, (0, 0, 1, 1))


def test_packing_accounts_for_alignment_and_keeps_the_last_partial_group():
    cfg, _, _ = _case("thd")
    work = TrainingWorkload((113, 137, 76, 94, 241), 2)
    rows = StepLayout.from_workload(work, TrainingParallelism(tp=2), dict(cfg, dp=1), (0, 0))
    assert rows.count == 4
    assert [m["samples"] for m in rows.ranks[0]["microbatches"]] == [[0], [1, 2], [3], [4]]
    assert [m["token_rows"] for m in rows.ranks[0]["microbatches"]] == [120, 224, 96, 248]
    assert rows.ranks[0]["microbatches"] == rows.ranks[1]["microbatches"]


def test_token_budget_replaces_width_and_splits_only_at_complete_sequences():
    cfg, mesh, _ = _case("thd")
    work = TrainingWorkload((39, 32, 43, 24, 40), 1, max_tokens_per_microbatch=80)
    layout = StepLayout.from_workload(work, mesh, cfg, (0, 1, 0, 1))
    assert layout.count == 2
    packs = [m for i in range(layout.count) for m in layout.column(i)[:2]]
    assert [s for m in packs for s in m["samples"]] == list(range(5))
    assert all(0 < m["token_rows"] <= 80 for m in packs)
    assert sum(m["token_rows"] for m in packs) == 184
    assert layout.column(0)[:2] == layout.column(0)[2:]
    with pytest.raises(ValueError, match="single aligned sequence"):
        StepLayout.from_workload(replace(work, max_tokens_per_microbatch=45), mesh, cfg, (0, 1, 0, 1))
    with pytest.raises(ValueError, match="empty pack"):
        StepLayout.from_workload(TrainingWorkload((8, 8, 8), 1), mesh, cfg, (0, 1, 0, 1))


def test_repacking_never_relaxes_context_or_tp_divisibility():
    cfg, mesh, _ = _case("thd")
    work = TrainingWorkload((257, 50, 64, 125), 2, max_tokens_per_microbatch=500)
    with pytest.raises(ValueError, match="THD limit"):
        StepLayout.from_workload(work, mesh, cfg, (0, 0, 1, 1))
    with pytest.raises(ValueError, match="longer context"):
        StepLayout.from_workload(
            replace(work, max_tokens_per_microbatch=None), mesh, dict(cfg, packing="bshd"), (0, 0, 1, 1)
        )
    with pytest.raises(ValueError, match="TP aligned"):
        StepLayout.from_workload(TrainingWorkload((7, 5, 3, 7), 1), mesh, dict(cfg, alignment=1), (0, 0, 1, 1))


@pytest.mark.parametrize("damage", ["peer", "duplicate", "count", "overflow", "histogram", "alignment", "truncation"])
def test_reject_invalid_physical_plan(damage):
    config, mesh, workload = _case("thd")
    replicas = (0, 0, 1, 1)
    rows = list(StepLayout.from_workload(workload, mesh, config, replicas).ranks)
    m = rows[0]["microbatches"][0]
    if damage == "peer":
        m["samples"] = [2, 1]
    if damage == "duplicate":
        rows[1]["rank"] = 0
    if damage == "count":
        rows[2]["microbatches"].pop()
    if damage == "overflow":
        config["seq_length"] = 16
    if damage == "histogram":
        m["token_histogram"] = {"x": 4}
    if damage == "alignment":
        m.update(attention_lengths=[7, 17])
    if damage == "truncation":
        m["lengths"] = [8, 17]
    with pytest.raises(ValueError):
        StepLayout.bind(rows, config, replicas)


@pytest.mark.parametrize("packing", ["bshd", "thd"])
def test_freeze_supervised_model_inputs_before_any_model_run(packing):
    config, mesh, _ = _case(packing)
    config.update(num_microbatches=1, micro_batch_size=1 if packing == "thd" else 2)
    samples = [dict(id=i, ids=[1] * n + [4], mask=[0] * n + [1]) for i, n in enumerate((3, 9, 7, 8))]
    step = [[samples[:2]], [samples[2:]]]
    schedule = StepLayout.from_batches(step, config, (0, 0, 1, 1))
    assert schedule.column(0)[0]["token_histogram"] == {"1": 12}
    assert schedule.column(0)[0]["attention_lengths"] == ([8, 16] if packing == "thd" else [16, 16])
    assert schedule.column(0)[3]["attention_lengths"] == ([8, 8] if packing == "thd" else [16, 16])
    samples[0]["mask"].pop()
    with pytest.raises(ValueError, match="masks"):
        StepLayout.from_batches(step, config, (0, 0, 1, 1))
