"""The framework calibration: what it measures, and how the graph consumes it.

The rate is one number per (model, framework build): seconds per million tokens spent in
kernels no op family names. These tests pin the classifier that decides what counts as
unnamed, the trace arithmetic that produces the rate, and the graph node that spends it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from srl.cost.training.framework_calibration import FrameworkCalibration
from srl.cost.training.megatron.builder import MegatronGraphBuilder
from srl.cost.training.megatron.ops import MegatronTrainingOps
from srl.profiler.adapters.megatron.calibrate import (
    build_calibration,
    is_unnamed_kernel,
    unnamed_seconds,
)
from srl.profiler.schema import ModelDescriptor, SequenceStats

_MODEL = ModelDescriptor(
    name="megatron-calibration-test",
    architecture="Qwen3ForCausalLM",
    num_layers=4,
    hidden_size=128,
    num_attention_heads=4,
    num_query_groups=2,
    parameter_count=1_000_000,
    extra={"intermediate_size": 256, "head_dim": 32, "qk_layernorm": True, "vocab_size": 1024},
)


class _UnitDatabase:
    def query_gemm(self, query):
        return 1.0

    def query_training_attention(self, query):
        return 1.0

    def query_elementwise(self, query):
        return 1.0

    def query_comm(self, query):
        return 1.0

    def query_gdn(self, query):
        return 1.0

    def query_optimizer(self, query):
        return 1.0


def _trace(tmp_path: Path) -> Path:
    """One chrome trace with a priced kernel, a GDN kernel and two unnamed ones."""
    events = [
        {"ph": "X", "cat": "kernel", "name": "nvjet_tst_320x128_64x3", "dur": 2000.0},
        {"ph": "X", "cat": "kernel", "name": "flash_fwd_kernel", "dur": 1000.0},
        {"ph": "X", "cat": "kernel", "name": "chunk_gated_delta_rule_fwd_kernel_h", "dur": 500.0},
        {"ph": "X", "cat": "kernel", "name": "direct_copy_kernel_cuda", "dur": 300.0},
        {"ph": "X", "cat": "kernel", "name": "## Call CompiledFxGraph abc123", "dur": 700.0},
        {"ph": "M", "cat": "cpu_op", "name": "ignored"},
    ]
    path = tmp_path / "trace_step0.json"
    path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
    return path


def test_priced_and_gdn_kernels_are_not_unnamed():
    assert not is_unnamed_kernel("nvjet_tst_320x128_64x3_1x2_h_bz_coopB_TNT")
    assert not is_unnamed_kernel("flash_bwd_dq_dk_dv_loop")
    assert not is_unnamed_kernel("rmsnorm_kernel")
    assert not is_unnamed_kernel("ncclDevKernel_AllGather_RING_LL")
    assert not is_unnamed_kernel("chunk_gated_delta_rule_fwd_kernel_h_blockdim64")
    assert not is_unnamed_kernel("causal_conv1d_fwd_kernel")


def test_staging_and_compiled_kernels_are_unnamed():
    assert is_unnamed_kernel("direct_copy_kernel_cuda")
    assert is_unnamed_kernel("unrolled_elementwise_kernel<CUDAFunctor_add<float>>")
    assert is_unnamed_kernel("CatArrayBatchedCopy")
    assert is_unnamed_kernel("## Call CompiledFxGraph fjcwema56xdlnzxovy")


def test_the_rate_divides_unnamed_seconds_by_tokens(tmp_path: Path):
    trace = _trace(tmp_path)
    # Only the copy (300 us) and the compiled region (700 us) are unnamed.
    assert unnamed_seconds(trace) == pytest.approx(1.0e-3)
    calibration = build_calibration(
        trace, trace, tokens=250_000, layers=5, step_wall_s=2.25e-3, model="m", evidence="unit"
    )
    assert calibration.unmatched_s_per_layer_mtoken == pytest.approx(1.0e-3 / (5 * 0.25))
    assert calibration.unmatched_s(250_000, 5) == pytest.approx(1.0e-3)
    assert calibration.unmatched_s(500_000, 5) == pytest.approx(2.0e-3)
    # Normalizing by layers is what lets one rate serve a different pipeline depth.
    assert calibration.unmatched_s(250_000, 10) == pytest.approx(2.0e-3)


def test_the_last_stage_extra_is_measured_between_the_two_traces(tmp_path: Path):
    first = _trace(tmp_path)
    extra = tmp_path / "trace_last.json"
    extra.write_text(
        json.dumps({"traceEvents": [
            {"ph": "X", "cat": "kernel", "name": "nvjet_tst_320x128_64x3", "dur": 2000.0},
            {"ph": "X", "cat": "kernel", "name": "direct_copy_kernel_cuda", "dur": 300.0},
            {"ph": "X", "cat": "kernel", "name": "## Call CompiledFxGraph abc", "dur": 700.0},
            {"ph": "X", "cat": "kernel", "name": "CatArrayBatchedCopy", "dur": 500.0},
        ]}),
        encoding="utf-8",
    )
    calibration = build_calibration(
        first, extra, tokens=250_000, layers=5, step_wall_s=2.25e-3, model="m", evidence="unit"
    )
    # The first trace carries 1.0 ms unnamed, the last 1.5 ms, over 5 layers and 0.25 Mtok.
    assert calibration.unmatched_s_per_layer_mtoken == pytest.approx(1.0e-3 / (5 * 0.25))
    assert calibration.last_stage_unmatched_s_per_layer_mtoken == pytest.approx(
        0.5e-3 / (5 * 0.25)
    )


def test_the_dispatch_rate_is_the_step_wall_minus_the_kernel_union(tmp_path: Path):
    """Kernel timestamps are GPU-side, so the union is invariant under the profiler."""
    trace = _trace(tmp_path)
    # Every synthetic kernel starts at ts=0, so the union is the longest single interval.
    from srl.profiler.adapters.megatron.calibrate import busy_union_seconds

    assert busy_union_seconds(trace) == pytest.approx(2.0e-3)
    calibration = build_calibration(
        trace, trace, tokens=250_000, layers=5, step_wall_s=2.25e-3, model="m", evidence="unit"
    )
    assert calibration.dispatch_s_per_mtoken == pytest.approx(0.25e-3 / 0.25)
    assert calibration.dispatch_s(250_000) == pytest.approx(0.25e-3)
    assert calibration.dispatch_s(500_000) == pytest.approx(0.5e-3)


def test_a_calibration_round_trips_and_refuses_missing_files(tmp_path: Path):
    calibration = FrameworkCalibration(
        framework="megatron_bridge",
        model="m",
        unmatched_s_per_layer_mtoken=12.5,
        evidence="unit",
    )
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(calibration.to_dict()), encoding="utf-8")
    assert FrameworkCalibration.from_json(path) == calibration
    with pytest.raises(ValueError, match="does not exist"):
        FrameworkCalibration.from_json(tmp_path / "missing.json")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"framework": "", "model": "m", "unmatched_s_per_layer_mtoken": 1.0},
        {"framework": "f", "model": "", "unmatched_s_per_layer_mtoken": 1.0},
        {"framework": "f", "model": "m", "unmatched_s_per_layer_mtoken": -1.0},
        {"framework": "f", "model": "m", "unmatched_s_per_layer_mtoken": float("nan")},
        {"framework": "f", "model": "m", "unmatched_s_per_layer_mtoken": 1.0, "logits_factor": -1.0},
        {"framework": "f", "model": "m", "unmatched_s_per_layer_mtoken": 1.0, "logits_factor": float("nan")},
    ],
)
def test_a_calibration_refuses_incomplete_documents(kwargs):
    with pytest.raises(ValueError):
        FrameworkCalibration(**kwargs)


def _ops(calibration: FrameworkCalibration | None) -> MegatronTrainingOps:
    return MegatronTrainingOps(
        _MODEL, tensor_parallel=1, recompute="none", calibration=calibration
    )


def _builder(calibration: FrameworkCalibration | None) -> MegatronGraphBuilder:
    return MegatronGraphBuilder(_ops(calibration))


def test_the_calibrated_builder_spends_the_rate_and_drops_the_plumbing_proxy():
    calibration = FrameworkCalibration(
        framework="megatron_bridge", model="m", unmatched_s_per_layer_mtoken=10.0
    )
    calibrated = _builder(calibration).build_microbatches(
        (SequenceStats.from_lengths((2048,)),), _parallelism()
    )
    unmatched = [node for node in calibrated.nodes if node.attribution == "unmatched"]
    # One node per microbatch, plus the last-stage node (zero here: the two traces were the
    # same file, so the last stage carries no extra).
    assert sum(node.duration_s or 0.0 for node in unmatched) == pytest.approx(
        10.0 * 4 * 2048 / 1e6
    )
    plumbing = [
        node
        for node in calibrated.nodes
        if getattr(node.query, "op_kind", None) == "tensor_plumbing"
    ]
    assert not plumbing, "the calibration replaces the staging proxy"

    plain = _builder(None).build_microbatches(
        (SequenceStats.from_lengths((2048,)),), _parallelism()
    )
    assert not [node for node in plain.nodes if node.attribution == "unmatched"]
    assert [
        node for node in plain.nodes
        if getattr(node.query, "op_kind", None) == "tensor_plumbing"
    ]


def test_the_logits_factor_scales_the_loss_head_nodes():
    """The head's gather/scatter and fp32 gradient path are not GEMMs the table measured."""
    calibration = FrameworkCalibration(
        framework="megatron_bridge", model="m", unmatched_s_per_layer_mtoken=0.0, logits_factor=2.0
    )
    microbatches = (SequenceStats.from_lengths((2048,)),)
    parallelism = _parallelism()
    calibrated = _builder(calibration).build_microbatches(microbatches, parallelism)
    logits = [node for node in calibrated.nodes if node.attribution == "logits"]
    assert logits and {node.scale for node in logits} == {2.0}
    plain = _builder(None).build_microbatches(microbatches, parallelism)
    plain_logits = [node for node in plain.nodes if node.attribution == "logits"]
    assert plain_logits and {node.scale for node in plain_logits} == {1.0}


def _parallelism():
    from srl.cost.training.base import TrainingParallelism

    return TrainingParallelism(tp=1, pp=1, dp=1)


def test_the_decomposition_grows_an_unmatched_term_only_when_calibrated():
    from srl.cost.training.megatron.composed import ComposedTraining

    calibration = FrameworkCalibration(
        framework="megatron_bridge", model="m", unmatched_s_per_layer_mtoken=10.0
    )
    microbatches = (SequenceStats.from_lengths((2048,)),)
    parallelism = _parallelism()

    plain = ComposedTraining(_UnitDatabase(), _ops(None), packing="bshd")
    calibrated = ComposedTraining(
        _UnitDatabase(), _ops(calibration), packing="bshd"
    )
    assert "unmatched" not in plain.decompose_microbatches(microbatches, parallelism)
    terms = calibrated.decompose_microbatches(microbatches, parallelism)
    assert terms["unmatched"] == pytest.approx(10.0 * 4 * 2048 / 1e6)
    assert sum(terms.values()) == pytest.approx(
        calibrated.predict_microbatches(microbatches, parallelism)
    )


def test_the_cli_refuses_a_calibration_from_another_model(tmp_path: Path):
    """A file names its model; applying it to another checkpoint must not be silent."""
    from omegaconf import OmegaConf

    from srl.cli.main import _load_framework_calibration

    model_a = tmp_path / "model-a"
    model_b = tmp_path / "model-b"
    model_a.mkdir()
    model_b.mkdir()
    calibration = FrameworkCalibration(
        framework="megatron_bridge", model=str(model_a), unmatched_s_per_layer_mtoken=1.0
    )
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(calibration.to_dict()), encoding="utf-8")

    matching = OmegaConf.create(
        {"framework_calibration_path": str(path), "model_path": str(model_a)}
    )
    assert _load_framework_calibration(
        matching, recompute="full", packing="bshd", tensor_parallel=2, dtype="bfloat16"
    ) == calibration

    mismatched = OmegaConf.create(
        {"framework_calibration_path": str(path), "model_path": str(model_b)}
    )
    with pytest.raises(ValueError, match="was measured on"):
        _load_framework_calibration(
            mismatched, recompute="full", packing="bshd", tensor_parallel=2, dtype="bfloat16"
        )

    wrong_framework = FrameworkCalibration(
        framework="fsdp", model=str(model_a), unmatched_s_per_layer_mtoken=1.0
    )
    path.write_text(json.dumps(wrong_framework.to_dict()), encoding="utf-8")
    with pytest.raises(ValueError, match="megatron_bridge calibration"):
        _load_framework_calibration(
            matching, recompute="full", packing="bshd", tensor_parallel=2, dtype="bfloat16"
        )

    empty = OmegaConf.create({"framework_calibration_path": "", "model_path": str(model_a)})
    assert _load_framework_calibration(
        empty, recompute="full", packing="bshd", tensor_parallel=2, dtype="bfloat16"
    ) is None


def test_build_calibration_records_the_configuration_it_was_traced_on(tmp_path: Path):
    trace = _trace(tmp_path)
    calibration = build_calibration(
        trace,
        trace,
        tokens=250_000,
        layers=5,
        step_wall_s=2.25e-3,
        model="m",
        recompute="full",
        packing="bshd",
        tensor_parallel=2,
        dtype="bfloat16",
    )
    assert calibration.trace_tokens == 250_000
    assert calibration.trace_layers == pytest.approx(5.0)
    assert calibration.trace_recompute == "full"
    assert calibration.trace_packing == "bshd"
    assert calibration.trace_tensor_parallel == 2
    assert calibration.trace_dtype == "bfloat16"
    assert calibration.trace_step_wall_s == pytest.approx(2.25e-3)
    restored = FrameworkCalibration.from_dict(calibration.to_dict())
    assert restored == calibration


def test_a_calibration_refuses_a_schedule_whose_population_differs(tmp_path: Path):
    """The unnamed population is a property of the traced switches, not of the model."""
    calibration = FrameworkCalibration(
        framework="megatron_bridge",
        model="m",
        unmatched_s_per_layer_mtoken=1.0,
        trace_recompute="full",
        trace_packing="bshd",
        trace_tensor_parallel=2,
        trace_dtype="bfloat16",
    )
    calibration.require_compatible(
        recompute="full", packing="bshd", tensor_parallel=2, dtype="bfloat16"
    )
    with pytest.raises(ValueError, match="recompute: traced 'full'"):
        calibration.require_compatible(
            recompute="none", packing="bshd", tensor_parallel=2, dtype="bfloat16"
        )
    with pytest.raises(ValueError, match="tensor_parallel: traced 2"):
        calibration.require_compatible(
            recompute="full", packing="bshd", tensor_parallel=1, dtype="bfloat16"
        )


def test_an_old_calibration_without_provenance_is_accepted():
    """Files written before the fields existed cannot be checked; they must still load."""
    calibration = FrameworkCalibration(
        framework="megatron_bridge", model="m", unmatched_s_per_layer_mtoken=1.0
    )
    calibration.require_compatible(
        recompute="none", packing="thd", tensor_parallel=4, dtype="float32"
    )
