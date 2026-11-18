"""Both preflights refuse to certify a session whose srl came from outside the tree they belong to."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from pin_fixtures import pin

ROOT = Path(__file__).resolve().parents[1]
ELSEWHERE = {"srl_file": "/elsewhere/srl/__init__.py", "editable_target": "/elsewhere/srl"}


@pytest.fixture
def env_home(tmp_path, monkeypatch):
    (tmp_path / "env").mkdir()
    (tmp_path / "env" / "simrl.sh").write_text("")
    monkeypatch.setenv("SIMRL_ENV_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "path", list(sys.path))
    return tmp_path


@pytest.fixture(autouse=True)
def scratch_base(tmp_path, monkeypatch):
    """Point the scratch base at a temporary directory, so a preflight never writes into the real `/tmp`."""
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")
    return pin.SCRATCH_BASE


def _load(unit: str):
    path = ROOT / "workflow" / unit / "scripts" / "preflight.py"
    spec = importlib.util.spec_from_file_location(f"{unit}_preflight_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("unit", ["validate", "analysis"])
def test_preflight_blocks_an_srl_from_outside_its_tree(unit, env_home, monkeypatch, capsys):
    module = _load(unit)
    monkeypatch.setattr(pin, "import_report", lambda: ELSEWHERE)
    assert module.main() == 1
    report = json.loads(capsys.readouterr().out)
    assert any("outside" in message for message in report["blocking"]), report["blocking"]
    assert any("workspace.py run <workspace>" in message for message in report["blocking"]), report["blocking"]
    assert report["srl_file"] == ELSEWHERE["srl_file"] and report["editable_target"] == ELSEWHERE["editable_target"]


@pytest.mark.parametrize("unit", ["validate", "analysis"])
def test_preflight_passes_an_srl_from_its_own_tree(unit, env_home, capsys):
    module = _load(unit)
    assert module.main() == 0, capsys.readouterr().out


@pytest.mark.parametrize("unit", ["validate", "analysis"])
def test_preflight_blocks_a_session_whose_environment_home_is_not_set(unit, env_home, monkeypatch, capsys):
    monkeypatch.delenv("SIMRL_ENV_HOME")
    module = _load(unit)
    assert module.main() == 1
    report = json.loads(capsys.readouterr().out)
    assert any("SIMRL_ENV_HOME is not set" in message for message in report["blocking"]), report["blocking"]


def test_the_analysis_preflight_checks_the_scratch_directory_of_its_code_root(
    env_home, monkeypatch, capsys, scratch_base
):
    monkeypatch.setenv(pin.ENV_ROOT, str(env_home / "alpha"))
    module = _load("analysis")
    code = module.main()
    report = json.loads(capsys.readouterr().out)
    assert code == 0, report["blocking"]
    assert report["scratch_root"] == str(pin.scratch_root()) == str(scratch_base / "alpha"), report["scratch_root"]
    assert (scratch_base / "alpha").is_dir(), "The preflight did not create the scratch directory it reported."
    assert not (scratch_base / ".preflight_probe").exists(), "The probe was written outside the code root's directory."
