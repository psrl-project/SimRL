"""The profiled server's scheduler mode follows the deployment, not a measurement default."""

from __future__ import annotations

from pathlib import Path

import pytest

from srl.profiler.adapters.vllm import VLLMSweepConfig
from srl.profiler.schema import ProfileValidationError

MODEL = "/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3-8B"

pytestmark = pytest.mark.skipif(not Path(MODEL).is_dir(), reason="Needs a local checkpoint.")


def _config(serve: dict | None = None) -> VLLMSweepConfig:
    return VLLMSweepConfig.from_dict(
        {
            "model": MODEL,
            "hardware": {"gpu_name": "H20", "gpu_count": 1, "gpu_memory_mib": 97871},
            "output_dir": "/tmp/srl-sweep-test",
            "experiment_name": "test",
            "serve": serve or {},
            "phases": {"prefill": {"parameters": [{"random-input-len": 1024, "random-output-len": 1}]}},
        }
    )


def test_async_scheduling_is_on_by_default() -> None:
    """vLLM's own default is async, and that is the cadence a deployment runs at."""
    assert _config().async_scheduling is True


def test_it_can_be_turned_off_explicitly() -> None:
    assert _config({"async_scheduling": False}).async_scheduling is False


def test_setting_it_through_serve_args_is_refused() -> None:
    """One place decides the mode, so a stray serve arg cannot silently disagree."""
    with pytest.raises(ProfileValidationError, match="serve.async_scheduling"):
        _config({"args": {"no-async-scheduling": True}})
