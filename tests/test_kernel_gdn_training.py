"""The GDN training family: the HF gated-delta-net layer, both directions, `fla` and `eager`.

Covers the cost-side contract only: the typed query, the op pair, the sweep and the grid.
The GPU runner has its own tests.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from srl.cost.kernel.database import GdnTrainingQuery, KernelDatabase
from srl.cost.kernel.hardware import load_gpu_spec
from srl.cost.kernel.interp import KernelCoverageError
from srl.cost.kernel.ops.base import families, op_for, ops_for_family
from srl.cost.kernel.ops.gdn_training import (
    GDN_TRAINING_BACKWARD_OP,
    GDN_TRAINING_FORWARD_OP,
    GDN_TRAINING_IMPLS,
)
from srl.cost.kernel.sol import FALLBACK_FLOORS_S, gdn_context_sol
from srl.profiler.kernel.grid.gdn_training import GdnTrainingPoint, gdn_training_points
from srl.profiler.kernel.sweep.gdn_training import GdnTrainingSweep
from srl.profiler.schema import ModelDescriptor, ProfileValidationError

# Qwen3.5-4B's GDN geometry.
_KEY_HEADS, _VALUE_HEADS, _HEAD_DIM = 16, 32, 128
_SLICE = (_KEY_HEADS, _VALUE_HEADS, _HEAD_DIM, "bfloat16", 64, "fla")


def _query(**overrides) -> GdnTrainingQuery:
    fields = dict(
        direction="forward",
        num_key_heads=_KEY_HEADS,
        num_value_heads=_VALUE_HEADS,
        head_dim=_HEAD_DIM,
        total_tokens=8192,
        gdn_impl="fla",
    )
    fields.update(overrides)
    return GdnTrainingQuery(**fields)


def _model(**overrides) -> ModelDescriptor:
    extra = {
        "linear_num_key_heads": _KEY_HEADS,
        "linear_num_value_heads": _VALUE_HEADS,
        "linear_key_head_dim": _HEAD_DIM,
        "linear_value_head_dim": _HEAD_DIM,
    }
    extra.update(overrides)
    return ModelDescriptor(
        name="test",
        architecture="Qwen3_5ForConditionalGeneration",
        num_layers=32,
        hidden_size=2560,
        num_attention_heads=16,
        num_query_groups=4,
        extra=extra,
    )


def _sol(op, *, slice_key=_SLICE, tokens=8192.0, floor_s=0.0):
    return op.sol(load_gpu_spec("h20"), slice_key=slice_key, coords=(tokens,), floor_s=floor_s)


# --- The query ---


def test_the_query_defaults_to_the_hf_backend_and_the_fla_chunk_size():
    query = _query()
    assert query.backend == "hf"
    assert query.chunk_size == 64
    assert query.attn_dtype == "bfloat16"


def test_the_query_selects_its_op_by_direction():
    assert _query(direction="forward").op_name == "gdn_training_forward"
    assert _query(direction="backward").op_name == "gdn_training_backward"


def test_the_query_keys_the_slice_and_coordinates_in_the_op_column_order():
    query = _query(attn_dtype="bf16", gdn_impl="eager")
    assert query.slice_key == (_KEY_HEADS, _VALUE_HEADS, _HEAD_DIM, "bfloat16", 64, "eager")
    assert query.coords == (8192.0,)
    for op in (GDN_TRAINING_FORWARD_OP, GDN_TRAINING_BACKWARD_OP):
        assert len(query.slice_key) == len(op.slice_columns)
        assert len(query.coords) == len(op.axis_columns)


def test_the_two_implementations_select_different_slices():
    """`fla` and `eager` are different kernels, so they must never share a utility surface."""
    assert _query(gdn_impl="fla").slice_key != _query(gdn_impl="eager").slice_key


def test_the_query_refuses_an_unknown_direction():
    with pytest.raises(KernelCoverageError, match="direction must be"):
        _query(direction="recompute")


def test_the_query_refuses_an_unknown_implementation():
    with pytest.raises(KernelCoverageError, match="Unknown GDN training implementation"):
        _query(gdn_impl="triton")


@pytest.mark.parametrize(
    "field", ["num_key_heads", "num_value_heads", "head_dim", "total_tokens", "chunk_size"]
)
@pytest.mark.parametrize("value", [0, -1])
def test_the_query_refuses_a_non_positive_dimension(field, value):
    with pytest.raises(KernelCoverageError, match=f"{field} must be positive"):
        _query(**{field: value})


# --- The ops ---


def test_both_directions_are_registered_as_their_own_ops_in_one_family():
    assert op_for("gdn_training_forward") is GDN_TRAINING_FORWARD_OP
    assert op_for("gdn_training_backward") is GDN_TRAINING_BACKWARD_OP
    assert GDN_TRAINING_FORWARD_OP.family == "gdn_training"
    assert GDN_TRAINING_BACKWARD_OP.family == "gdn_training"
    assert "gdn_training" in families()
    assert {op.name for op in ops_for_family("gdn_training")} == {
        "gdn_training_forward",
        "gdn_training_backward",
    }


def test_the_family_is_separate_from_the_vllm_rollout_gdn_family():
    """Two different kernels must not share a directory, a `floors.json` or a fitted floor."""
    assert op_for("gdn_context").family == "gdn"
    assert GDN_TRAINING_FORWARD_OP.family != op_for("gdn_context").family
    assert {op.name for op in ops_for_family("gdn")} == {"gdn_context", "gdn_decode"}


@pytest.mark.parametrize("op", [GDN_TRAINING_FORWARD_OP, GDN_TRAINING_BACKWARD_OP])
def test_the_table_columns_are_slice_then_axis_then_latency(op):
    assert op.slice_columns == (
        "num_key_heads",
        "num_value_heads",
        "head_dim",
        "attn_dtype",
        "chunk_size",
        "gdn_impl",
    )
    assert op.axis_columns == ("total_tokens",)
    assert op.table_columns() == op.slice_columns + op.axis_columns + ("latency_s",)


@pytest.mark.parametrize("op", [GDN_TRAINING_FORWARD_OP, GDN_TRAINING_BACKWARD_OP])
def test_the_ops_fit_a_floor_and_run_eager(op):
    """HF training runs no CUDA graphs, so the launch cost is on the critical path."""
    assert op.fits_floor is True
    assert op.graph_replayed is False
    assert op.median_timed is True


def test_the_implementation_set_is_fla_and_the_torch_fallback():
    assert GDN_TRAINING_IMPLS == ("fla", "eager")


@pytest.mark.parametrize("op", [GDN_TRAINING_FORWARD_OP, GDN_TRAINING_BACKWARD_OP])
def test_every_floor_taking_op_has_a_fallback_floor_under_the_hf_backend(op):
    assert FALLBACK_FLOORS_S["hf"][op.name] > 0.0


# --- The roofline ---


def test_the_forward_roofline_is_the_rollout_gdn_context_roofline():
    """The training layer does the same recurrence, so the forward reuses the linear SOL."""
    expected = gdn_context_sol(
        load_gpu_spec("h20"),
        total_tokens=8192,
        num_key_heads=_KEY_HEADS,
        num_value_heads=_VALUE_HEADS,
        head_dim=_HEAD_DIM,
        attn_dtype="bfloat16",
        chunk_size=64,
    )
    assert _sol(GDN_TRAINING_FORWARD_OP) == expected


def test_the_roofline_is_linear_in_the_token_total():
    """A quadratic SOL would leave the fitted utility to absorb the curvature."""
    for op in (GDN_TRAINING_FORWARD_OP, GDN_TRAINING_BACKWARD_OP):
        short = _sol(op, tokens=8192.0)
        long = _sol(op, tokens=16384.0)
        assert long.math_s == pytest.approx(2.0 * short.math_s)
        assert long.memory_s > short.memory_s


def test_the_backward_roofline_is_a_declared_multiple_of_the_forward():
    assert GDN_TRAINING_FORWARD_OP.flop_multiplier == 1.0
    assert GDN_TRAINING_BACKWARD_OP.flop_multiplier == 2.5
    forward = _sol(GDN_TRAINING_FORWARD_OP)
    backward = _sol(GDN_TRAINING_BACKWARD_OP)
    assert backward.math_s == pytest.approx(2.5 * forward.math_s)
    assert backward.memory_s == pytest.approx(2.5 * forward.memory_s)


def test_the_two_implementations_share_one_roofline():
    """The implementation selects the kernel that runs, not the work it must do."""
    fla = _sol(GDN_TRAINING_FORWARD_OP, slice_key=(*_SLICE[:5], "fla"))
    eager = _sol(GDN_TRAINING_FORWARD_OP, slice_key=(*_SLICE[:5], "eager"))
    assert fla == eager


def test_the_floor_binds_when_the_work_is_smaller_than_it():
    floor_s = 1.0
    for op in (GDN_TRAINING_FORWARD_OP, GDN_TRAINING_BACKWARD_OP):
        assert _sol(op, tokens=512.0, floor_s=floor_s).latency_s == floor_s


def test_an_unknown_implementation_is_refused_by_the_roofline():
    with pytest.raises(ValueError, match="Unknown GDN training implementation"):
        _sol(GDN_TRAINING_FORWARD_OP, slice_key=(*_SLICE[:5], "triton"))


# --- The sweep ---


def test_the_sweep_measures_both_implementations_by_default():
    sweep = GdnTrainingSweep.from_dict({"total_tokens": [512, 1024]})
    assert sweep.total_tokens == (512, 1024)
    assert sweep.gdn_impls == ("fla", "eager")


def test_the_sweep_parses_an_explicit_implementation_list():
    sweep = GdnTrainingSweep.from_dict({"total_tokens": [512], "gdn_impls": ["eager"]})
    assert sweep.gdn_impls == ("eager",)


@pytest.mark.parametrize("op", [GDN_TRAINING_FORWARD_OP, GDN_TRAINING_BACKWARD_OP])
def test_the_ops_parse_their_sweep_subtree_into_the_sweep_type(op):
    assert isinstance(op.parse_sweep({"total_tokens": [512]}), GdnTrainingSweep)


@pytest.mark.parametrize("value", [[], [4, 0], [-1]])
def test_the_sweep_refuses_an_empty_or_non_positive_token_grid(value):
    with pytest.raises(ProfileValidationError, match="gdn_training.total_tokens"):
        GdnTrainingSweep.from_dict({"total_tokens": value})


def test_the_sweep_refuses_an_unknown_implementation():
    """Caught at config parse rather than after a GPU sweep has already run."""
    with pytest.raises(ProfileValidationError, match="gdn_training.gdn_impls"):
        GdnTrainingSweep.from_dict({"total_tokens": [512], "gdn_impls": ["fla", "triton"]})


def test_the_sweep_refuses_an_unknown_implementation_built_directly():
    with pytest.raises(ProfileValidationError, match="gdn_training.gdn_impls"):
        GdnTrainingSweep(total_tokens=(512,), gdn_impls=("triton",))


def test_the_sweep_refuses_empty_implementations():
    with pytest.raises(ProfileValidationError, match="gdn_training.gdn_impls"):
        GdnTrainingSweep.from_dict({"total_tokens": [512], "gdn_impls": []})


def test_the_sweep_refuses_a_bare_string_for_implementations():
    """`gdn_impls: fla` would otherwise iterate as the characters f, l and a."""
    with pytest.raises(ProfileValidationError, match="gdn_training.gdn_impls"):
        GdnTrainingSweep.from_dict({"total_tokens": [512], "gdn_impls": "fla"})


# --- The grid ---


def test_the_grid_reads_the_models_unsharded_gdn_heads():
    """The HF layer runs on one rank's full heads, so no tensor-parallel split applies."""
    points = gdn_training_points(_model(), GdnTrainingSweep(total_tokens=(512, 2048)))
    assert {(p.num_key_heads, p.num_value_heads, p.head_dim) for p in points} == {
        (_KEY_HEADS, _VALUE_HEADS, _HEAD_DIM)
    }


def test_the_grid_is_one_point_per_token_count_and_implementation():
    sweep = GdnTrainingSweep(total_tokens=(512, 2048, 8192))
    points = gdn_training_points(_model(), sweep)
    assert len(points) == 3 * 2
    assert len(set(points)) == len(points)
    assert {(p.total_tokens, p.gdn_impl) for p in points} == {
        (tokens, impl) for tokens in (512, 2048, 8192) for impl in ("fla", "eager")
    }


def test_points_are_ordered_implementation_major_then_tokens():
    """The runner pins an implementation once and walks every token count under it."""
    points = gdn_training_points(_model(), GdnTrainingSweep(total_tokens=(512, 2048)))
    assert points[0] == GdnTrainingPoint(
        num_key_heads=_KEY_HEADS,
        num_value_heads=_VALUE_HEADS,
        head_dim=_HEAD_DIM,
        total_tokens=512,
        gdn_impl="fla",
    )
    assert [(p.gdn_impl, p.total_tokens) for p in points] == [
        ("fla", 512),
        ("fla", 2048),
        ("eager", 512),
        ("eager", 2048),
    ]


def test_the_grid_follows_the_sweeps_implementation_list():
    sweep = GdnTrainingSweep(total_tokens=(512,), gdn_impls=("eager",))
    assert {p.gdn_impl for p in gdn_training_points(_model(), sweep)} == {"eager"}


def test_a_model_without_gdn_fields_is_refused():
    model = ModelDescriptor(
        name="dense",
        architecture="Qwen3ForCausalLM",
        num_layers=36,
        hidden_size=4096,
        num_attention_heads=32,
        num_query_groups=8,
        extra={"head_dim": 128},
    )
    with pytest.raises(ProfileValidationError, match="linear_num_key_heads"):
        gdn_training_points(model, GdnTrainingSweep(total_tokens=(512,)))


# --- The database ---

_VERSION = "4.56.0"
_TOKENS = (1024, 4096, 16384)
# Forward latency in seconds per token count, per implementation. Eager is the slow one.
_LATENCY_S = {"fla": (4e-4, 1.2e-3, 4.4e-3), "eager": (2e-3, 6e-3, 2.2e-2)}


def _write_forward_table(root: Path) -> None:
    rows = [(impl, tokens, latency) for impl, series in _LATENCY_S.items() for tokens, latency in zip(_TOKENS, series)]
    count = len(rows)
    path = root / "h20" / "gdn_training" / "hf" / _VERSION / "gdn_training_forward_perf.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "framework": ["hf"] * count,
                "version": [_VERSION] * count,
                "device": ["NVIDIA H20"] * count,
                "op_name": ["gdn_training_forward"] * count,
                "kernel_source": ["transformers.Qwen3_5GatedDeltaNet"] * count,
                "num_key_heads": [_KEY_HEADS] * count,
                "num_value_heads": [_VALUE_HEADS] * count,
                "head_dim": [_HEAD_DIM] * count,
                "attn_dtype": ["bfloat16"] * count,
                "chunk_size": [64] * count,
                "gdn_impl": [row[0] for row in rows],
                "total_tokens": [row[1] for row in rows],
                "latency_s": [row[2] for row in rows],
            }
        ),
        path,
    )


@pytest.mark.parametrize("impl", GDN_TRAINING_IMPLS)
def test_the_database_prices_each_implementation_from_its_own_table_rows(tmp_path, impl):
    """A measured point reproduces its latency, and the other implementation's rows never leak in."""
    _write_forward_table(tmp_path)
    database = KernelDatabase.from_root(tmp_path, gpu="h20")
    for tokens, latency in zip(_TOKENS, _LATENCY_S[impl]):
        priced = database.query_gdn_training(_query(gdn_impl=impl, total_tokens=tokens))
        assert priced == pytest.approx(latency, rel=1e-6)


def test_a_direction_with_no_table_is_a_coverage_error(tmp_path):
    _write_forward_table(tmp_path)
    database = KernelDatabase.from_root(tmp_path, gpu="h20")
    with pytest.raises(KernelCoverageError):
        database.query_gdn_training(_query(direction="backward"))
