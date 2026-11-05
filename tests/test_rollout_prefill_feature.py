"""Every rollout model prices the quadratic prefill term through the same switch.

The fitted artifacts were regressed on `sum_l2` from prefix-free traces, where
`2 * prefill_work == sum_l2` exactly. So `chunk_work` must be an identity on prefix-free
workloads for every model, and only change the answer when a prefix was cached.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from srl.cli.main import build_rollout_cost
from srl.cost.rollout import DistServe, PSRLFitted, UnifiedRoofline
from srl.cost.rollout.base import RolloutWorkload

_REPO = Path(__file__).resolve().parents[1]
_PSRL_ARTIFACT = _REPO / "outputs/cost/qwen3_8b/rollout_psrl.json"


def _models():
    return {
        "roofline": lambda: UnifiedRoofline(
            F=0.01, W=0.002, G=1e-6, A_p=2e-6, A_d=1e-7
        ),
        "psrl": lambda: PSRLFitted(
            prefill_attn_b=0.001,
            prefill_attn_k=2e-10,
            prefill_other_floor=0.01,
            prefill_other_b=0.002,
            prefill_other_k=1e-7,
            decode_attn_b=0.001,
            decode_attn_k=1e-10,
            decode_other_floor=0.01,
            decode_other_b=0.001,
            decode_other_k=1e-7,
        ),
        "distserve": lambda: DistServe(
            h=4096, m=11008, C1=1e-9, C2=1e-10, C3=0.01, C4=1e-12, C5=1e-12, F=0.0
        ),
    }


def _prefill(prefix: int, chunk: int, requests: int = 1) -> RolloutWorkload:
    length = prefix + chunk
    return RolloutWorkload.from_step(
        float(requests * chunk),
        float(requests * length * length),
        0.0,
        requests,
        float(requests * length),
        requests * chunk * (prefix + chunk / 2),
        requests,
    )


@pytest.mark.parametrize("name", sorted(_models()))
def test_chunk_work_equals_mean_extent_without_a_prefix(name):
    fold = _models()[name]()
    work = _models()[name]()
    fold.prefill_attention = "mean_extent"
    work.prefill_attention = "chunk_work"
    workload = _prefill(prefix=0, chunk=4096, requests=3)
    assert work.predict(workload) == fold.predict(workload)


@pytest.mark.parametrize("name", sorted(_models()))
def test_chunk_work_prices_below_mean_extent_under_a_prefix(name):
    fold = _models()[name]()
    work = _models()[name]()
    fold.prefill_attention = "mean_extent"
    work.prefill_attention = "chunk_work"
    workload = _prefill(prefix=14336, chunk=2048, requests=1)
    assert work.predict(workload) < fold.predict(workload)


@pytest.mark.parametrize("name", sorted(_models()))
def test_missing_moments_fall_back_to_the_mean_extent_feature(name):
    fold = _models()[name]()
    work = _models()[name]()
    fold.prefill_attention = "mean_extent"
    work.prefill_attention = "chunk_work"
    workload = RolloutWorkload.from_step(2048.0, 8192.0**2, 0.0, 1, 8192.0)
    assert work.prefill_attention_feature(workload) == 8192.0**2
    assert work.predict(workload) == fold.predict(workload)


def test_an_unknown_mode_is_refused():
    model = _models()["roofline"]()
    with pytest.raises(ValueError, match="Unknown prefill_attention"):
        model.prefill_attention = "profiled"


@pytest.mark.skipif(not _PSRL_ARTIFACT.is_file(), reason="Needs a fitted psrl artifact.")
def test_the_config_applies_the_mode_to_a_fitted_artifact():
    config = OmegaConf.create(
        {
            "name": "psrl",
            "artifact_path": str(_PSRL_ARTIFACT),
            "prefill_attention": "chunk_work",
            "parallelism": {"tp": 1, "pp": 1, "dp": 1, "cp": 1},
        }
    )
    model = build_rollout_cost(config)
    assert model.prefill_attention == "chunk_work"
