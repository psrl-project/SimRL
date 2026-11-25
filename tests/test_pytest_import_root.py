"""A bare pytest tests the srl that sits next to it, not the one the editable install names."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.core

ROOT = Path(__file__).resolve().parents[1]

WHERE = """\
import os
import pathlib

import srl


def test_srl_is_the_one_next_to_the_tests():
    here = pathlib.Path(__file__).resolve().parents[1]
    assert pathlib.Path(srl.__file__).resolve().is_relative_to(here), srl.__file__


def test_a_stand_in_fingerprint_is_set():
    assert os.environ.get("SIMRL_CODE_FINGERPRINT"), "Tests would write manifests that carry no fingerprint."
"""


def test_a_bare_pytest_imports_the_srl_beside_its_tests(tmp_path):
    (tmp_path / "srl").mkdir()
    (tmp_path / "srl" / "__init__.py").write_text("")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_where.py").write_text(WHERE)
    shutil.copy(ROOT / "tests" / "conftest.py", tmp_path / "tests" / "conftest.py")
    shutil.copy(ROOT / "tests" / "git_fixtures.py", tmp_path / "tests" / "git_fixtures.py")
    shutil.copy(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    done = subprocess.run(
        [str(Path(sys.executable).parent / "pytest"), "-q", "-p", "no:cacheprovider", "-m", ""],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
