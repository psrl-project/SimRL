"""Check module boundaries without a checkpoint, kernel tables or a running GPU."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("module", "forbidden"),
    [
        ("srl.cost.rollout", ["srl.cost.kernel", "pyarrow", "srl.cost.training"]),
        ("srl.cost.graph.semantic.compiler_fx", ["srl.cost.rollout", "srl.cost.training"]),
        ("srl.cost.rollout.program.runtime", ["srl.cost.training"]),
        ("srl.cost.training.megatron.program.runtime", ["srl.cost.rollout"]),
    ],
)
def test_cost_imports_are_independent(module, forbidden):
    probe = """
import importlib
import sys

importlib.import_module(sys.argv[1])
for prefix in sys.argv[2:]:
    loaded = [k for k in sys.modules if k == prefix or k.startswith(prefix + ".")]
    assert not loaded, f"unexpectedly imported {loaded}"
"""
    result = subprocess.run([sys.executable, "-c", probe, module, *forbidden], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
