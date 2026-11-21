"""The re-run trace of a row is written under the scratch directory of the code root that re-runs it."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from workspace_fixtures import identity

ROOT = Path(__file__).resolve().parents[1]
ROW_ID = "kv0.60/thunder_5s"
ROW_KEY = "kv0.60_thunder_5s"


@pytest.fixture
def observe(tmp_path, monkeypatch):
    """Load `observe.py` by path, with the scratch base and the checkout that holds `outputs/` inside `tmp_path`."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(identity, "SCRATCH_BASE", tmp_path / "scratch")
    path = ROOT / "workflow" / "analysis" / "scripts" / "observe.py"
    spec = importlib.util.spec_from_file_location("observe_paths_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path / "checkout")
    return module


def _read(observe, tmp_path, readers="kv_pool"):
    summary = tmp_path / "exp" / "summary.json"
    return observe.main(
        ["read", "--summary", str(summary), "--row-id", ROW_ID, "--gate-tag", "base", "--readers", readers]
    )


def _passing_gate(observe, tmp_path) -> Path:
    """Write the fidelity record a passing replay leaves in `outputs/`, and return its directory."""
    out_dir = tmp_path / "checkout" / "outputs" / "analysis" / "exp" / ROW_KEY
    out_dir.mkdir(parents=True)
    (out_dir / "fidelity_base.json").write_text(json.dumps({"ok": True, "kv_blocks": 100, "block_size": 16}))
    return out_dir


def test_the_trace_directory_of_a_row_is_under_the_scratch_root_of_the_code_root(observe, monkeypatch, tmp_path):
    summary = tmp_path / "exp" / "summary.json"
    monkeypatch.setenv(identity.ENV_ROOT, str(tmp_path / "alpha"))
    trace_dir, out_dir = observe._paths(summary, ROW_ID)
    assert trace_dir == identity.scratch_root() / "exp" / ROW_KEY
    assert trace_dir == tmp_path / "scratch" / "alpha" / "exp" / ROW_KEY
    assert out_dir == tmp_path / "checkout" / "outputs" / "analysis" / "exp" / ROW_KEY


def test_two_code_roots_replaying_one_row_write_to_different_trace_directories(observe, monkeypatch, tmp_path):
    summary = tmp_path / "exp" / "summary.json"
    monkeypatch.setenv(identity.ENV_ROOT, str(tmp_path / "alpha"))
    first, _ = observe._paths(summary, ROW_ID)
    monkeypatch.setenv(identity.ENV_ROOT, str(tmp_path / "beta"))
    second, _ = observe._paths(summary, ROW_ID)
    assert first != second, f"Both code roots trace into {first}."


def test_read_refuses_a_trace_directory_that_another_workspace_wrote(observe, monkeypatch, tmp_path, capsys):
    out_dir = _passing_gate(observe, tmp_path)
    monkeypatch.setenv(identity.ENV_ROOT, str(tmp_path / "alpha"))
    written = tmp_path / "scratch" / "alpha" / "exp" / ROW_KEY
    written.mkdir(parents=True)
    monkeypatch.setenv(identity.ENV_ROOT, str(tmp_path / "beta"))
    before = sorted(path.name for path in (tmp_path / "scratch").iterdir())

    assert _read(observe, tmp_path) == 2
    output = capsys.readouterr().out
    looked_in = tmp_path / "scratch" / "beta" / "exp" / ROW_KEY
    assert str(looked_in) in output, output
    assert "'beta'" in output and "workspace run" in output and "same dev workspace" in output, output
    assert not looked_in.exists() and not looked_in.parent.exists(), "Read created the directory it looked in."
    after = sorted(path.name for path in (tmp_path / "scratch").iterdir())
    assert after == before, f"Read created a scratch directory: {after!r}."
    assert not (out_dir / "diagnosis_base.json").exists(), "Read merged a diagnosis for a trace it never saw."


def test_read_runs_on_a_trace_directory_that_exists(observe, monkeypatch, tmp_path, capsys):
    out_dir = _passing_gate(observe, tmp_path)
    monkeypatch.setenv(identity.ENV_ROOT, str(tmp_path / "alpha"))
    trace_dir = tmp_path / "scratch" / "alpha" / "exp" / ROW_KEY
    trace_dir.mkdir(parents=True)

    assert _read(observe, tmp_path) == 0
    assert "ran" in capsys.readouterr().out
    assert (out_dir / "diagnosis_base.json").is_file(), "Read did not merge its diagnosis."


def _fake_modules(sim):
    """Return a `_load` stand-in whose rerun, diagnose and collect modules need no real simulator."""
    modules = {
        "observe_rerun": SimpleNamespace(
            run=lambda row, root, trace_dir, probes=(), allow_silent_probes=False: (sim, None, 1),
            fidelity=lambda row, measured: [("span", True)],
        ),
        "observe_diagnose": SimpleNamespace(),
        "observe_collect": SimpleNamespace(measure=lambda sim, result, n_instances: {}),
    }
    return lambda name, path: modules[name]


def test_run_prints_the_trace_directory_it_wrote(observe, monkeypatch, tmp_path, capsys):
    summary = tmp_path / "exp" / "summary.json"
    summary.parent.mkdir()
    summary.write_text(json.dumps({"rows": [{"row_id": ROW_ID, "rerun": {"spec": "s"}}]}))
    monkeypatch.setenv(identity.ENV_ROOT, str(tmp_path / "alpha"))
    sim = SimpleNamespace(cfg=SimpleNamespace(kv_blocks=100, block_size=16))
    monkeypatch.setattr(observe, "_load", _fake_modules(sim))

    code = observe.main(["run", "--summary", str(summary), "--row-id", ROW_ID])
    assert code == 0
    assert str(tmp_path / "scratch" / "alpha" / "exp" / ROW_KEY) in capsys.readouterr().out
