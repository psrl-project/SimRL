"""The `gdn_scan` family: its grid, its query, and the SP token basis Megatron needs."""

from __future__ import annotations

import pytest

from srl.cost.kernel.database import GdnScanQuery
from srl.cost.kernel.interp import KernelCoverageError
from srl.cost.kernel.ops.base import families, ops_for_family
from srl.cost.training.megatron.ops import MegatronTrainingOps
from srl.profiler.kernel.grid.gdn_scan import gdn_scan_points
from srl.profiler.kernel.sweep.gdn_scan import GdnScanSweep
from srl.profiler.schema import ModelDescriptor


def _model() -> ModelDescriptor:
    return ModelDescriptor(
        name="qwen35-scan-test",
        architecture="Qwen3_5ForCausalLM",
        num_layers=8,
        hidden_size=256,
        num_attention_heads=4,
        num_query_groups=2,
        parameter_count=1_000_000,
        extra={
            "intermediate_size": 512,
            "vocab_size": 1024,
            "head_dim": 64,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "full_attention_interval": 4,
        },
    )


def test_the_family_is_registered_with_both_directions():
    assert "gdn_scan" in families()
    assert sorted(op.name for op in ops_for_family("gdn_scan")) == [
        "gdn_scan_backward",
        "gdn_scan_forward",
    ]


def test_the_grid_divides_the_heads_by_tensor_parallel():
    points = gdn_scan_points(
        _model(), GdnScanSweep(total_tokens=(512, 4096)), tensor_parallel=2
    )
    assert [(p.num_key_heads, p.num_value_heads, p.head_dim, p.total_tokens) for p in points] == [
        (8, 16, 32, 512),
        (8, 16, 32, 4096),
    ]


def test_the_query_keys_the_fla_backend_and_the_token_axis():
    query = GdnScanQuery(
        direction="backward", num_key_heads=8, num_value_heads=16, head_dim=32, total_tokens=1024
    )
    assert query.backend == "fla"
    assert query.op_name == "gdn_scan_backward"
    assert query.slice_key == (8, 16, 32, "bfloat16", 64)
    assert query.coords == (1024.0,)
    with pytest.raises(KernelCoverageError, match="direction"):
        GdnScanQuery(
            direction="sideways", num_key_heads=8, num_value_heads=16, head_dim=32,
            total_tokens=1024,
        )


def test_the_megatron_query_uses_the_sequence_parallel_slice():
    """Megatron's GDN never gathers the sequence, so the kernels see `tokens / sp`."""
    ops = MegatronTrainingOps(_model(), tensor_parallel=2, recompute="full")
    (forward, multiplier), = ops.forward_gdn_scan_queries([8192])
    assert forward.direction == "forward"
    assert forward.total_tokens == 4096
    assert multiplier == 6  # 8 layers, every fourth full attention: 6 linear-attention layers
    (backward, _), = ops.backward_gdn_scan_queries([8192])
    assert backward.direction == "backward"
    assert backward.total_tokens == 4096

    plain = MegatronTrainingOps(
        _model(), tensor_parallel=2, recompute="full", sequence_parallel=False
    )
    (unchanged, _), = plain.forward_gdn_scan_queries([8192])
    assert unchanged.total_tokens == 8192
