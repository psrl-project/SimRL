"""Pin the composed Megatron graph against the Qwen3.5-4B/9B BSHD campaigns.

Qwen3.5 cannot run packed sequences in this Megatron build (the GDN layer refuses them), so the
cells are BSHD. Six shapes each, 4096-49152 tokens at one and four microbatches, measured on
verified-idle H20 cards. Like `test_training_composed_accuracy.py` this is a local instrument: it
reads tables and profile JSONL under `outputs/`, which is gitignored, and skips cleanly without
them.

The 4B figure is the one that moved for a hardware reason rather than a modelling one: the first
campaign's mesh included a card that measures up to 21% slower at 16k tokens and read 17.10%.
The re-run on idle cards is 11.02% with a flat residual, and that flatness is the property the
test pins alongside the number.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from srl.cost.training.megatron.composed import ComposedTraining
from srl.cost.training.validate import load_training_records, score_composed_training

_REPO = Path(__file__).resolve().parents[1]
_CASES = {
    "qwen3_5_4b": {
        "tables": _REPO / "outputs/profile/qwen35_4b/kernel_tp2/kernel",
        "records": _REPO / "outputs/profile/qwen35_4b/megatron_tp2_pp2_bshd/profiles/megatron_bridge.jsonl",
        "checkpoint": "/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3.5-4B",
        "records_expected": 6,
        "mre": 11.02,
        "spread_pp": 1.6,
    },
    "qwen3_5_9b": {
        "tables": _REPO / "outputs/profile/qwen35_9b/kernel_tp2/kernel",
        "records": _REPO / "outputs/profile/qwen35_9b/megatron_tp2_pp2_bshd/profiles/megatron_bridge.jsonl",
        "checkpoint": "/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3.5-9B",
        "records_expected": 6,
        "mre": 4.14,
        "spread_pp": 6.0,
    },
}


def _scored(case: dict) -> object:
    model = ComposedTraining.from_checkpoint(
        case["tables"],
        case["checkpoint"],
        gpu="h20",
        tensor_parallel=2,
        recompute="full",
        packing="bshd",
        base_dir=_REPO,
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
    assert result.signed_mean_percent == pytest.approx(-case["mre"], abs=0.5), (
        "the residual stopped being a uniform under-prediction"
    )
    per_record = [100.0 * abs(c.relative_error) for c in result.comparisons]
    assert max(per_record) - min(per_record) <= case["spread_pp"], (
        "the residual is no longer flat, so it is a shape term rather than a scale one"
    )
