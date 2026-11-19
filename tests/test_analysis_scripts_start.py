"""The analysis scripts with a command line must start as scripts, not only when a test loads them by path."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "analysis" / "scripts"


@pytest.mark.parametrize("script", ["prepare.py", "zoom.py", "observe.py", "hypotheses.py", "observations.py"])
def test_an_analysis_script_starts_as_a_script(script):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / script), "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, f"{script} does not start as a script: {done.stderr[-500:]}"
