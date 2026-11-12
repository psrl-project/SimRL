"""Pin the composed Megatron graph against the Qwen3.5-4B/9B BSHD campaigns.

Qwen3.5 cannot run packed sequences in this Megatron build (the GDN layer refuses them), so the
cells are BSHD. Six shapes each, 4096-49152 tokens at one and four microbatches, measured on
verified-idle H20 cards. Like `test_training_composed_accuracy.py` this is a local instrument: it
reads tables and profile JSONL under `outputs/`, which is gitignored, and skips cleanly without
them.

The figures pinned here are the calibrated model's: each case loads the framework calibration
measured from two step traces of the same checkpoint (`outputs/calibration/`): an ordinary stage's
unnamed kernels, the last stage's extra staging, and the loss head over its table time. Without it
the same cells read 11.02% (4B) and 4.14% (9B); BOTH numbers matter, so the uncalibrated 4B is
asserted too. The 4B PP=2 case is the one that exposed an earlier cancellation: a single
per-token rate plus the un-corrected logits head happened to trade errors and read 0.74%. The 4B figure also moved once
for a hardware reason: the first campaign's mesh included a card that measures up to 21% slower
at 16k tokens and read 17.10% before the idle-card re-run.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from srl.cost.training.framework_calibration import FrameworkCalibration
from srl.cost.training.megatron.composed import ComposedTraining
from srl.cost.training.validate import load_training_records, score_composed_training

_REPO = Path(__file__).resolve().parents[1]
_CASES = {
    "qwen3_5_4b": {
        "tables": _REPO / "outputs/profile/qwen35_4b/kernel_tp2/kernel",
        "records": _REPO / "outputs/profile/qwen35_4b/megatron_tp2_pp2_bshd/profiles/megatron_bridge.jsonl",
        "checkpoint": "/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3.5-4B",
        "records_expected": 6,
        "calibration": _REPO / "outputs/calibration/qwen35_4b_megatron_bridge.json",
        "mre": 4.51,
        "uncalibrated_mre": 11.02,
        "spread_pp": 2.5,
    },
    "qwen3_5_4b_pp1": {
        "tables": _REPO / "outputs/profile/qwen35_4b/kernel_tp2/kernel",
        "records": _REPO / "outputs/profile/qwen35_4b/megatron_tp2_pp1_bshd/profiles/megatron_bridge.jsonl",
        "checkpoint": "/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3.5-4B",
        "records_expected": 4,
        "calibration": _REPO / "outputs/calibration/qwen35_4b_megatron_bridge.json",
        "mre": 1.87,
        "spread_pp": 4.0,
    },
    "qwen3_5_9b": {
        "tables": _REPO / "outputs/profile/qwen35_9b/kernel_tp2/kernel",
        "records": _REPO / "outputs/profile/qwen35_9b/megatron_tp2_pp2_bshd/profiles/megatron_bridge.jsonl",
        "checkpoint": "/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3.5-9B",
        "records_expected": 6,
        "calibration": _REPO / "outputs/calibration/qwen35_9b_megatron_bridge.json",
        "mre": 1.21,
        "spread_pp": 3.0,
    },
}


def _calibration(case: dict) -> FrameworkCalibration | None:
    path = case.get("calibration")
    if path is None or not path.is_file():
        return None
    return FrameworkCalibration.from_json(path)


def _scored(case: dict, *, calibrated: bool = True) -> object:
    calibration = _calibration(case) if calibrated else None
    model = ComposedTraining.from_checkpoint(
        case["tables"],
        case["checkpoint"],
        gpu="h20",
        tensor_parallel=2,
        recompute="full",
        packing="bshd",
        base_dir=_REPO,
        calibration=calibration,
    )
    records = load_training_records(case["records"], packing="bshd")
    return score_composed_training(model, records)


@pytest.mark.parametrize("name", sorted(_CASES))
def test_qwen35_bshd_cells_are_within_the_pinned_error(name: str):
    case = _CASES[name]
    if not case["tables"].is_dir() or not case["records"].is_file():
        pytest.skip("Measured tables and BSHD profile records are machine-local.")
    result = _scored(case)
    assert result.record_count == case["records_expected"]
    assert result.mre_percent == pytest.approx(case["mre"], abs=0.5)
    # Calibrated residuals scatter around zero rather than sharing one sign.
    assert abs(result.signed_mean_percent) <= result.mre_percent
    per_record = [100.0 * abs(c.relative_error) for c in result.comparisons]
    assert max(per_record) - min(per_record) <= case["spread_pp"]
    if "uncalibrated_mre" in case:
        plain = _scored(case, calibrated=False)
        assert plain.mre_percent == pytest.approx(case["uncalibrated_mre"], abs=0.5)
