"""The replay trace of a row is written under the scratch directory of the code root that replays it."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from pin_fixtures import pin

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def observe(tmp_path, monkeypatch):
    """Load `observe.py` by path, as the other analysis tests do, with the scratch base inside `tmp_path`."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")
    path = ROOT / "workflow" / "analysis" / "scripts" / "observe.py"
    spec = importlib.util.spec_from_file_location("observe_paths_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_trace_directory_of_a_row_is_under_the_scratch_root_of_the_code_root(observe, monkeypatch, tmp_path):
    summary = tmp_path / "exp" / "summary.json"
    monkeypatch.setenv(pin.ENV_ROOT, str(tmp_path / "alpha"))
    trace_dir, out_dir = observe._paths(summary, "kv0.60/thunder_5s")
    assert trace_dir == pin.scratch_root() / "exp" / "kv0.60_thunder_5s"
    assert trace_dir == tmp_path / "scratch" / "alpha" / "exp" / "kv0.60_thunder_5s"
    assert out_dir == ROOT / "outputs" / "analysis" / "exp" / "kv0.60_thunder_5s"


def test_two_code_roots_replaying_one_row_write_to_different_trace_directories(observe, monkeypatch, tmp_path):
    summary = tmp_path / "exp" / "summary.json"
    monkeypatch.setenv(pin.ENV_ROOT, str(tmp_path / "alpha"))
    first, _ = observe._paths(summary, "kv0.60/thunder_5s")
    monkeypatch.setenv(pin.ENV_ROOT, str(tmp_path / "beta"))
    second, _ = observe._paths(summary, "kv0.60/thunder_5s")
    assert first != second, f"Both code roots trace into {first}."
