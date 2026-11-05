"""The profiler's light import boundary.

`srl.cost.training` imports `srl.profiler.schema`, which executes
`srl/profiler/__init__.py`. That package must not reach `adapters/`, whose FSDP adapter
imports torch at module scope. `srl.cli.main` imports the KV capacity probe at module
scope, so it must stay torch-free as well.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

_HEAVY_ROOTS = ("torch", "vllm", "transformer_engine", "flashinfer")


def _assert_light_import(module: str) -> None:
    code = (
        f"import {module}, sys\n"
        f"loaded = sorted(m for m in sys.modules if m.split('.')[0] in {_HEAVY_ROOTS!r})\n"
        f"assert not loaded, '{module} pulled in ' + ', '.join(loaded)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("module", ["srl.profiler", "srl.cli.main"])
def test_the_light_import_paths_stay_torch_free(module: str):
    _assert_light_import(module)


def test_the_profiler_root_no_longer_exports_training_search():
    import srl.profiler as profiler

    for gone in ("ModelConstraints", "TrainingCandidate", "enumerate_training_candidates"):
        assert not hasattr(profiler, gone), f"{gone} should live under adapters.megatron."
