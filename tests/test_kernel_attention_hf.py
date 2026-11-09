"""The HF attention family: the flash-attn kernel the FSDP model runs, in both layouts.

Covers the cost-side contract only: the typed query, the op pair, the sweep and the grid.
The GPU runner has its own tests.
"""

from __future__ import annotations

import pytest

from srl.cost.kernel.database import HfAttentionQuery
from srl.cost.kernel.hardware import load_gpu_spec
from srl.cost.kernel.interp import KernelCoverageError
from srl.cost.kernel.ops.attention_hf import (
    HF_ATTENTION_BACKWARD_OP,
    HF_ATTENTION_FORWARD_OP,
    HF_ATTENTION_LAYOUTS,
)
from srl.cost.kernel.ops.base import op_for
from srl.profiler.kernel.grid.attention_hf import HfAttentionPoint, hf_attention_points
from srl.profiler.kernel.sweep import HfAttentionSweep
from srl.profiler.schema import ModelDescriptor, ProfileValidationError

_SLICE = (4, 128, "bfloat16", "bshd")


def _query(**overrides) -> HfAttentionQuery:
    fields = dict(
        direction="forward", num_heads=16, num_kv_heads=4, head_dim=128, batch_size=2, seq_len=4096
    )
    fields.update(overrides)
    return HfAttentionQuery(**fields)


def _model(*, heads: int | None = 32, kv_heads: int | None = 8) -> ModelDescriptor:
    return ModelDescriptor(
        name="test",
        architecture="Qwen3ForCausalLM",
        num_layers=36,
        hidden_size=4096,
        num_attention_heads=heads,
        num_query_groups=kv_heads,
        extra={"head_dim": 128},
    )


def _sol(op, *, slice_key=_SLICE, num_heads=16.0, batch=1.0, seq=4096.0):
    return op.sol(
        load_gpu_spec("h20"), slice_key=slice_key, coords=(num_heads, batch, seq), floor_s=0.0
    )


# --- The query ---


def test_the_query_defaults_to_the_hf_backend():
    """The database default is `vllm`, which names no directory for this family."""
    assert _query().backend == "hf"
    assert _query().layout == "bshd"


def test_the_query_selects_its_op_by_direction():
    assert _query(direction="forward").op_name == "hf_attention_forward"
    assert _query(direction="backward").op_name == "hf_attention_backward"


def test_the_query_keys_the_slice_and_coordinates_in_the_op_column_order():
    query = _query(attn_dtype="bf16", layout="thd", batch_size=1)
    assert query.slice_key == (4, 128, "bfloat16", "thd")
    assert query.coords == (16.0, 1.0, 4096.0)
    for op in (HF_ATTENTION_FORWARD_OP, HF_ATTENTION_BACKWARD_OP):
        assert len(query.slice_key) == len(op.slice_columns)
        assert len(query.coords) == len(op.axis_columns)


def test_the_query_refuses_an_unknown_direction():
    with pytest.raises(KernelCoverageError, match="direction must be"):
        _query(direction="recompute")


@pytest.mark.parametrize("field", ["num_heads", "num_kv_heads", "head_dim", "batch_size", "seq_len"])
@pytest.mark.parametrize("value", [0, -1])
def test_the_query_refuses_a_non_positive_dimension(field, value):
    with pytest.raises(KernelCoverageError, match=f"{field} must be positive"):
        _query(**{field: value})


def test_the_query_refuses_a_layout_flash_attn_has_no_entry_point_for():
    with pytest.raises(KernelCoverageError, match="Unknown HF attention layout"):
        _query(layout="bhsd")


def test_a_thd_query_must_be_one_packed_row():
    """THD packs every sequence into one row behind `cu_seqlens`, so there is no batch axis."""
    assert _query(layout="thd", batch_size=1).layout == "thd"
    with pytest.raises(KernelCoverageError, match="batch_size == 1"):
        _query(layout="thd", batch_size=2)


def test_a_bshd_query_may_carry_a_batch():
    assert _query(layout="bshd", batch_size=8).batch_size == 8


# --- The ops ---


def test_both_directions_are_registered_as_their_own_ops():
    assert op_for("hf_attention_forward") is HF_ATTENTION_FORWARD_OP
    assert op_for("hf_attention_backward") is HF_ATTENTION_BACKWARD_OP
    assert HF_ATTENTION_FORWARD_OP.family == "attention_hf"
    assert HF_ATTENTION_BACKWARD_OP.family == "attention_hf"


def test_the_family_is_separate_from_the_te_training_attention_family():
    """Two kernels must not share a directory, a `floors.json` or a fitted floor."""
    assert op_for("training_attention_forward").family == "attention_training"
    assert HF_ATTENTION_FORWARD_OP.family != op_for("training_attention_forward").family


@pytest.mark.parametrize("op", [HF_ATTENTION_FORWARD_OP, HF_ATTENTION_BACKWARD_OP])
def test_the_table_columns_are_slice_then_axis_then_latency(op):
    assert op.slice_columns == ("num_key_value_heads", "head_dim", "attn_dtype", "layout")
    assert op.axis_columns == ("num_heads", "batch_size", "seq_len")
    assert op.table_columns() == op.slice_columns + op.axis_columns + ("latency_s",)


@pytest.mark.parametrize("op", [HF_ATTENTION_FORWARD_OP, HF_ATTENTION_BACKWARD_OP])
def test_the_ops_fit_a_floor_and_run_eager(op):
    """HF training runs no CUDA graphs, so the launch cost is on the critical path."""
    assert op.fits_floor is True
    assert op.graph_replayed is False


def test_the_layout_set_is_the_two_flash_attn_entry_points():
    assert HF_ATTENTION_LAYOUTS == ("bshd", "thd")


# --- The roofline ---


def test_the_backward_roofline_is_a_larger_multiple_than_the_forward():
    assert HF_ATTENTION_FORWARD_OP.flop_multiplier == 1.0
    assert HF_ATTENTION_BACKWARD_OP.flop_multiplier == 2.5
    forward = _sol(HF_ATTENTION_FORWARD_OP, seq=8192.0).latency_s
    backward = _sol(HF_ATTENTION_BACKWARD_OP, seq=8192.0).latency_s
    assert backward > 2.0 * forward


def test_the_roofline_is_quadratic_in_the_sequence_length():
    """A linear SOL would leave the fitted utility to absorb the curvature."""
    assert _sol(HF_ATTENTION_FORWARD_OP, seq=8192.0).math_s == pytest.approx(
        4.0 * _sol(HF_ATTENTION_FORWARD_OP, seq=4096.0).math_s
    )


def test_the_roofline_grows_linearly_with_the_batch():
    """Flash attention never attends across batch rows, so a batch is that many sequences."""
    one = _sol(HF_ATTENTION_FORWARD_OP, batch=1.0)
    four = _sol(HF_ATTENTION_FORWARD_OP, batch=4.0)
    assert four.math_s == pytest.approx(4.0 * one.math_s)
    assert four.memory_s == pytest.approx(4.0 * one.memory_s)


def test_the_roofline_grows_with_the_head_count():
    assert _sol(HF_ATTENTION_FORWARD_OP, num_heads=32.0).math_s > _sol(
        HF_ATTENTION_FORWARD_OP, num_heads=16.0
    ).math_s


def test_the_two_layouts_share_one_roofline():
    """Layout selects the kernel entry point, not the work, and THD packs one row."""
    bshd = _sol(HF_ATTENTION_FORWARD_OP, slice_key=(4, 128, "bfloat16", "bshd"))
    thd = _sol(HF_ATTENTION_FORWARD_OP, slice_key=(4, 128, "bfloat16", "thd"))
    assert bshd == thd


def test_the_floor_binds_when_the_work_is_smaller_than_it():
    floor_s = 1.0
    components = HF_ATTENTION_FORWARD_OP.sol(
        load_gpu_spec("h20"), slice_key=_SLICE, coords=(16.0, 1.0, 512.0), floor_s=floor_s
    )
    assert components.latency_s == floor_s


def test_a_non_positive_dimension_is_refused_by_the_roofline():
    with pytest.raises(ValueError, match="positive dimensions"):
        _sol(HF_ATTENTION_FORWARD_OP, batch=0.0)


def test_an_unknown_layout_is_refused_by_the_roofline():
    with pytest.raises(ValueError, match="Unknown HF attention layout"):
        _sol(HF_ATTENTION_FORWARD_OP, slice_key=(4, 128, "bfloat16", "bhsd"))


# --- The sweep ---


def test_the_sweep_measures_both_layouts_by_default():
    sweep = HfAttentionSweep.from_dict({"batch_sizes": [1], "seq_lens": [512], "num_heads": [8]})
    assert sweep.layouts == ("bshd", "thd")


def test_the_sweep_parses_every_axis():
    sweep = HfAttentionSweep.from_dict(
        {
            "batch_sizes": [1, 2, 4],
            "seq_lens": [512, 2048],
            "num_heads": [8, 16],
            "layouts": ["thd"],
        }
    )
    assert sweep.batch_sizes == (1, 2, 4)
    assert sweep.seq_lens == (512, 2048)
    assert sweep.num_heads == (8, 16)
    assert sweep.layouts == ("thd",)


def test_the_ops_parse_their_sweep_subtree_into_the_sweep_type():
    subtree = {"batch_sizes": [1], "seq_lens": [512], "num_heads": [8]}
    assert isinstance(HF_ATTENTION_FORWARD_OP.parse_sweep(subtree), HfAttentionSweep)
    assert isinstance(HF_ATTENTION_BACKWARD_OP.parse_sweep(subtree), HfAttentionSweep)


@pytest.mark.parametrize("field", ["batch_sizes", "seq_lens", "num_heads"])
def test_the_sweep_refuses_a_non_positive_grid_value(field):
    value = {"batch_sizes": [1], "seq_lens": [512], "num_heads": [8]}
    value[field] = [4, 0]
    with pytest.raises(ProfileValidationError, match=f"attention_hf.{field}"):
        HfAttentionSweep.from_dict(value)


@pytest.mark.parametrize("field", ["batch_sizes", "seq_lens", "num_heads"])
def test_the_sweep_refuses_an_empty_grid(field):
    value = {"batch_sizes": [1], "seq_lens": [512], "num_heads": [8]}
    value[field] = []
    with pytest.raises(ProfileValidationError, match=f"attention_hf.{field}"):
        HfAttentionSweep.from_dict(value)


def test_the_sweep_refuses_an_unknown_layout():
    """Caught at config parse rather than after a GPU sweep has already run."""
    with pytest.raises(ProfileValidationError, match="attention_hf.layouts"):
        HfAttentionSweep.from_dict(
            {"batch_sizes": [1], "seq_lens": [512], "num_heads": [8], "layouts": ["bshd", "bhsd"]}
        )


def test_the_sweep_refuses_an_unknown_layout_built_directly():
    with pytest.raises(ProfileValidationError, match="attention_hf.layouts"):
        HfAttentionSweep(batch_sizes=(1,), seq_lens=(512,), num_heads=(8,), layouts=("bhsd",))


def test_the_sweep_refuses_empty_layouts():
    with pytest.raises(ProfileValidationError, match="attention_hf.layouts"):
        HfAttentionSweep.from_dict(
            {"batch_sizes": [1], "seq_lens": [512], "num_heads": [8], "layouts": []}
        )


def test_the_sweep_refuses_a_bare_string_for_layouts():
    """`layouts: thd` would otherwise iterate as the characters t, h and d."""
    with pytest.raises(ProfileValidationError, match="attention_hf.layouts"):
        HfAttentionSweep.from_dict(
            {"batch_sizes": [1], "seq_lens": [512], "num_heads": [8], "layouts": "thd"}
        )


# --- The grid ---


def _sweep(**overrides) -> HfAttentionSweep:
    fields = dict(batch_sizes=(1, 2, 4), seq_lens=(512, 2048), num_heads=(8, 16, 32))
    fields.update(overrides)
    return HfAttentionSweep(**fields)


def test_kv_heads_follow_the_models_gqa_ratio():
    """Qwen3-8B is 32 query heads to 8 KV heads, so every sweep point keeps 4:1."""
    points = hf_attention_points(_model(heads=32, kv_heads=8), _sweep())
    assert {point.num_heads: point.num_kv_heads for point in points} == {8: 2, 16: 4, 32: 8}


def test_kv_heads_never_round_down_to_zero():
    points = hf_attention_points(_model(heads=32, kv_heads=8), _sweep(num_heads=(2,)))
    assert {point.num_kv_heads for point in points} == {1}


def test_a_model_without_query_groups_is_multi_head_attention():
    points = hf_attention_points(_model(heads=32, kv_heads=None), _sweep(num_heads=(8,)))
    assert {point.num_kv_heads for point in points} == {8}


def test_thd_points_use_batch_one_and_bshd_points_use_the_configured_batches():
    points = hf_attention_points(_model(), _sweep())
    thd_batches = {point.batch_size for point in points if point.layout == "thd"}
    bshd_batches = {point.batch_size for point in points if point.layout == "bshd"}
    assert thd_batches == {1}
    assert bshd_batches == {1, 2, 4}


def test_a_thd_point_is_not_repeated_per_configured_batch():
    """THD has no batch axis, so three configured batches must not triple its rows."""
    points = hf_attention_points(_model(), _sweep(layouts=("thd",)))
    assert len(points) == 3 * 2
    assert len(set(points)) == len(points)


def test_the_grid_is_the_full_cross_product_per_layout():
    points = hf_attention_points(_model(), _sweep())
    bshd = [point for point in points if point.layout == "bshd"]
    thd = [point for point in points if point.layout == "thd"]
    assert len(bshd) == 3 * 3 * 2
    assert len(thd) == 3 * 2
    assert {(point.num_heads, point.batch_size, point.seq_len) for point in bshd} == {
        (heads, batch, seq) for heads in (8, 16, 32) for batch in (1, 2, 4) for seq in (512, 2048)
    }


def test_points_are_ordered_layout_major_then_heads_then_batch_then_seq():
    """The runner builds its tensors in this order, so one head count reuses its allocations."""
    points = hf_attention_points(_model(), _sweep(batch_sizes=(1, 2), seq_lens=(512, 2048), num_heads=(8, 16)))
    assert points[0] == HfAttentionPoint(
        layout="bshd", num_heads=8, num_kv_heads=2, head_dim=128, batch_size=1, seq_len=512
    )
    assert points[1].seq_len == 2048
    assert points[2].batch_size == 2
    assert points[4].num_heads == 16
    assert [point.layout for point in points] == ["bshd"] * 8 + ["thd"] * 4


def test_the_head_dim_comes_from_the_model():
    points = hf_attention_points(_model(), _sweep())
    assert {point.head_dim for point in points} == {128}


def test_a_model_without_attention_heads_is_refused():
    with pytest.raises(ProfileValidationError, match="num_attention_heads"):
        hf_attention_points(_model(heads=None, kv_heads=None), _sweep())


def test_every_grid_point_is_a_valid_query_for_both_directions():
    """The grid and the query validate independently, and must agree on what a point is."""
    for point in hf_attention_points(_model(), _sweep()):
        for direction in ("forward", "backward"):
            query = HfAttentionQuery(
                direction=direction,
                num_heads=point.num_heads,
                num_kv_heads=point.num_kv_heads,
                head_dim=point.head_dim,
                batch_size=point.batch_size,
                seq_len=point.seq_len,
                layout=point.layout,
            )
            assert len(query.slice_key) == len(op_for(query.op_name).slice_columns)
