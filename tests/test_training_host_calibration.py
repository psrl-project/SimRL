"""The host-side calibration: per-host coefficients, their file, and the ops overrides."""

from __future__ import annotations

import json

import pytest

from srl.cost.training.fsdp_ops import HOST_STALL_BY_GDN_IMPL, FsdpTrainingOps, HostStall
from srl.cost.training.host_calibration import HostCalibration
from srl.profiler.schema import ModelDescriptor

_HYBRID = ModelDescriptor(
    name="host-test",
    architecture="Qwen3_5ForCausalLM",
    num_layers=4,
    hidden_size=64,
    num_attention_heads=4,
    num_query_groups=2,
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


def test_a_host_calibration_round_trips_through_its_document(tmp_path):
    calibration = HostCalibration(
        host="28.49.55.40",
        gdn_stall={"eager": HostStall(per_chunk_pass_s=4.0e-4), "fla": HostStall(per_pass_s=6e-3)},
        offload_s_per_parameter=6.0e-9,
        evidence="outputs/profile/qwen35_4b/fsdp_host_matrix_remote",
    )
    path = tmp_path / "host.json"
    path.write_text(json.dumps(calibration.to_dict()), encoding="utf-8")
    restored = HostCalibration.from_json(path)
    assert restored == calibration
    assert restored.stall_for("eager").per_chunk_pass_s == pytest.approx(4.0e-4)
    assert restored.offload_s_per_parameter == pytest.approx(6.0e-9)


def test_a_calibration_without_a_matching_implementation_falls_back_to_the_default():
    calibration = HostCalibration(host="h", gdn_stall={"fla": HostStall(per_pass_s=1e-3)})
    assert calibration.stall_for("eager") is HOST_STALL_BY_GDN_IMPL["eager"]


def test_an_unknown_implementation_is_refused_rather_than_ignored():
    with pytest.raises(ValueError, match="unknown GDN implementations"):
        HostCalibration(host="h", gdn_stall={"triton": HostStall(per_pass_s=1e-3)})


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        HostCalibration.from_json(tmp_path / "absent.json")


def test_the_ops_read_the_offload_coefficient_from_the_calibration():
    ops = FsdpTrainingOps(_HYBRID, optimizer_offload=True, offload_s_per_parameter=1.0e-9)
    assert ops.offload_optimizer_s(parameter_count=4096, world_size=8) == pytest.approx(512e-9)


def test_the_ops_read_the_gdn_stall_from_the_calibration():
    stall = HostStall(per_chunk_pass_s=1.0e-3)
    ops = FsdpTrainingOps(_HYBRID, gdn_impl="eager", host_stall=stall)
    chunks = -(-(128 + 128) // 64)
    assert ops.host_stall_s((128, 128)) == pytest.approx(2 * 3 * chunks * 1.0e-3)
