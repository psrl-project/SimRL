"""The composed FSDP cost: shared planning, memory arithmetic, and the CLI contract."""

from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from srl.config.schema import TrainingCostConfig
from srl.cost.training.base import TrainingParallelism, TrainingWorkload
from srl.cost.training.composed_fsdp import build_composed_fsdp_cost
from srl.cost.training.fsdp_memory import analytic_fsdp_memory
from srl.cost.training.fsdp_ops import FsdpTrainingOps
from srl.cost.training.graph.builders.fsdp import FsdpGraphBuilder
from srl.profiler.schema import ModelDescriptor

_CHECKPOINT = Path("/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3.5-4B")
_TABLES = Path(__file__).resolve().parent.parent / "outputs/profile/qwen35_4b/kernel_tp1/kernel"

_HYBRID = ModelDescriptor(
    name="composed-fsdp-test",
    architecture="Qwen3_5ForCausalLM",
    num_layers=4,
    hidden_size=64,
    num_attention_heads=4,
    num_query_groups=4,
    parameter_count=65536,
    extra={
        "head_dim": 16,
        "intermediate_size": 128,
        "vocab_size": 256,
        "qk_layernorm": True,
        "full_attention_interval": 2,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
    },
)


class _StubDatabase:
    """Resolve every query to one second, so only the plan and the terms are exercised."""

    def _one(self, query):
        return 1.0

    def __getattr__(self, name):
        if name.startswith("query_"):
            return self._one
        raise AttributeError(name)


def _builder(sequence_parallel: int = 4) -> tuple[FsdpGraphBuilder, FsdpTrainingOps]:
    ops = FsdpTrainingOps(
        _HYBRID,
        recompute="full",
        layout="thd",
        gdn_impl="eager",
        sequence_parallel=sequence_parallel,
        optimizer_offload=True,
    )
    builder = FsdpGraphBuilder(
        ops, world_size=8, sequence_parallel=sequence_parallel, packing="thd"
    )
    return builder, ops


def _workload() -> TrainingWorkload:
    return TrainingWorkload(
        sequence_lengths=(8192, 8192, 8192, 8192),
        micro_batch_size=1,
        schedule="fsdp",
        recompute="full",
    )


def test_ulysses_planning_groups_replicas_then_slices_each_sequence():
    """The rank plans across dp//sp replicas and sees a 1/sp slice of each sequence."""
    builder, _ = _builder(sequence_parallel=4)
    plan = builder.plan(_workload(), TrainingParallelism(dp=8))
    assert len(plan) == 2
    assert [item.lengths for item in plan] == [(2048,), (2048,)]
    assert sum(item.sum_tokens for item in plan) == 4096
    assert max(item.sum_tokens for item in plan) == 2048


def test_plain_fsdp_planning_does_not_slice():
    builder, _ = _builder(sequence_parallel=1)
    workload = TrainingWorkload(
        sequence_lengths=(8192,) * 8,
        micro_batch_size=1,
        schedule="fsdp",
        recompute="full",
    )
    plan = builder.plan(workload, TrainingParallelism(dp=8))
    # The planner returns the critical rank's microbatches, not every rank's.
    assert len(plan) == 1
    assert plan[0].lengths == (8192,)


def test_the_composed_cost_prices_the_graph_and_memory_on_one_plan():
    builder, _ = _builder()
    cost = build_composed_fsdp_cost(
        _HYBRID,
        database=_StubDatabase(),
        builder=builder,
        world_size=8,
        replicate_size=1,
        optimizer_offload=True,
        recompute="full",
        packing="thd",
    )
    workload = _workload()
    parallelism = TrainingParallelism(dp=8)
    estimate = cost.estimate(workload, parallelism)
    assert estimate.latency_s > 0.0
    expected = analytic_fsdp_memory(
        _HYBRID,
        tokens_per_microbatch=2048,
        shard_size=8,
        optimizer_offload=True,
        recompute="full",
        layout="thd",
    )
    assert estimate.peak_memory_bytes == int(round(expected.allocated_bytes))
    assert estimate.diagnostics["schedule"] == "fsdp"


def test_the_memory_half_reads_the_largest_microbatch_from_the_builder():
    """A ragged plan must be priced on its largest microbatch, not on a re-derived one."""
    builder, _ = _builder(sequence_parallel=1)
    cost = build_composed_fsdp_cost(
        _HYBRID,
        database=_StubDatabase(),
        builder=builder,
        world_size=8,
        replicate_size=1,
        optimizer_offload=True,
        recompute="full",
        packing="thd",
    )
    workload = TrainingWorkload(
        sequence_lengths=(8192, 8192, 256, 256, 256, 256, 256, 256),
        micro_batch_size=1,
        schedule="fsdp",
        recompute="full",
    )
    plan = builder.plan(workload, TrainingParallelism(dp=8))
    tokens = max(item.sum_tokens for item in plan)
    expected = analytic_fsdp_memory(
        _HYBRID,
        tokens_per_microbatch=tokens,
        shard_size=8,
        optimizer_offload=True,
        recompute="full",
        layout="thd",
    )
    assert cost.estimate(workload, TrainingParallelism(dp=8)).peak_memory_bytes == int(
        round(expected.allocated_bytes)
    )


def test_the_schema_carries_the_composed_fields():
    config = TrainingCostConfig()
    assert config.kernel_table_root == ""
    assert config.gpu == ""
    assert config.model_path == ""
    assert config.utility_surface == "pchip"


def _config(**overrides):
    value = {
        "name": "composed",
        "kernel_table_root": "/nonexistent/tables",
        "gpu": "h20",
        "model_path": "/nonexistent/checkpoint",
        "parallelism": {"tp": 1, "pp": 1, "dp": 8, "cp": 1},
        "activation_recompute": "full",
        "packing": "thd",
        "gdn_impl": "eager",
        "optimizer_offload": True,
    }
    value.update(overrides)
    return OmegaConf.create(value)


@pytest.mark.parametrize("field", ["kernel_table_root", "gpu", "model_path"])
def test_the_cli_requires_the_tables_gpu_and_checkpoint(field):
    from srl.cli.main import build_training_cost

    with pytest.raises(ValueError, match=field):
        build_training_cost(_config(**{field: ""}))


def test_a_shard_and_replicate_that_do_not_fill_the_mesh_are_refused():
    from srl.cli.main import build_training_cost

    with pytest.raises(ValueError, match="must equal parallelism.dp"):
        build_training_cost(_config(shard_size=2, replicate_size=2))


def test_token_budget_batching_needs_a_budget():
    from srl.cli.main import build_training_cost

    with pytest.raises(ValueError, match="max_tokens_per_rank"):
        build_training_cost(_config(batching_mode="token_budget"))


@pytest.mark.skipif(
    not (_CHECKPOINT / "config.json").exists() or not _TABLES.is_dir(),
    reason="Needs the Qwen3.5-4B checkpoint and its profiled kernel tables.",
)
def test_the_composed_cost_builds_against_the_real_qwen35_tables():
    from srl.cli.main import build_training_cost

    cost = build_training_cost(
        _config(
            kernel_table_root=str(_TABLES),
            model_path=str(_CHECKPOINT),
            parallelism={"tp": 1, "pp": 1, "dp": 8, "cp": 1},
            sequence_parallel=4,
            replicate_size=1,
            packing="thd",
            activation_recompute="full",
            gdn_impl="eager",
            optimizer_offload=True,
        )
    )
    workload = TrainingWorkload(
        sequence_lengths=(8192, 8192, 8192, 8192),
        micro_batch_size=1,
        schedule="fsdp",
        recompute="full",
    )
    estimate = cost.estimate(workload, TrainingParallelism(dp=8))
    assert estimate.latency_s > 0.0
    assert estimate.peak_memory_bytes > 0
