"""An analysis agent's plugins live under workflow/analysis/experiments/ and load without touching srl/."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib
import pytest
from diagnosis_run_fixtures import run_mixed_verl
from test_rerun_probes import DRIVER, _fidelity, _row, rerun
from workspace_fixtures import identity

matplotlib.use("Agg")

import srl.diagnosis.readers.base as reader_base
import srl.visualizer.diagnosis as figure_module
from srl._discovery import import_plugin_files
from srl.telemetry import JsonlStore
from srl.telemetry import probe as probe_module

ROOT = Path(__file__).resolve().parents[1]

READER = """
from srl.diagnosis.readers import Reader, register_reader


@register_reader("scratch_steps")
class ScratchSteps(Reader):
    keys = ("scratch_steps",)

    def read(self, ctx):
        return {"scratch_steps": len(ctx.steps_)}
"""

PROBE = """
from srl.telemetry.probe import Probe, register_probe


@register_probe("scratch_probe")
class ScratchProbe(Probe):
    events = ("publish_weights",)

    def sample(self, event, snapshot, emit):
        emit(inflight=len(snapshot.inflight()))
"""

FIGURE = """
from srl.visualizer.diagnosis import register_figure


@register_figure("scratch_figure")
def render(plotter):
    return plotter.placeholder("scratch_figure.png", "from a scratch file")
"""


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


diagnose = _load("diagnose_scratch_tests", ROOT / "workflow" / "analysis" / "scripts" / "diagnose.py")


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """Fresh registries, and no scratch module left in `sys.modules` for the next test to skip."""
    monkeypatch.setattr(reader_base, "READER_REGISTRY", dict(reader_base.READER_REGISTRY))
    monkeypatch.setattr(reader_base, "_KEY_OWNER", dict(reader_base._KEY_OWNER))
    monkeypatch.setattr(probe_module, "PROBE_REGISTRY", dict(probe_module.PROBE_REGISTRY))
    monkeypatch.setattr(figure_module, "FIGURE_REGISTRY", dict(figure_module.FIGURE_REGISTRY))
    yield
    for name in [name for name in sys.modules if name.startswith("analysis_scratch.")]:
        del sys.modules[name]


def _write(base: Path, kind: str, name: str, source: str) -> None:
    (base / kind).mkdir(parents=True, exist_ok=True)
    (base / kind / f"{name}.py").write_text(source)


# --- the loader ---


def test_a_missing_directory_is_not_an_error(tmp_path):
    assert import_plugin_files(tmp_path / "absent", "analysis_scratch.readers") == []


def test_every_file_is_imported_once_and_underscore_files_are_skipped(tmp_path):
    _write(tmp_path, "readers", "scratch_steps", READER)
    _write(tmp_path, "readers", "_helper", "raise RuntimeError('must not be imported')\n")
    first = import_plugin_files(tmp_path / "readers", "analysis_scratch.readers")
    again = import_plugin_files(tmp_path / "readers", "analysis_scratch.readers")
    assert first == ["scratch_steps"] and again == [], f"Unexpected loads: {first!r} then {again!r}."
    assert "scratch_steps" in reader_base.READER_REGISTRY, "The file did not register its reader."


def test_a_file_that_fails_to_import_names_itself_and_can_be_fixed_and_reloaded(tmp_path):
    _write(tmp_path, "readers", "half_written", "raise RuntimeError('half written')\n")
    with pytest.raises(ImportError, match="half_written.py"):
        import_plugin_files(tmp_path / "readers", "analysis_scratch.readers")
    _write(tmp_path, "readers", "half_written", READER)
    assert import_plugin_files(tmp_path / "readers", "analysis_scratch.readers") == ["half_written"], (
        "A fixed file was not picked up after its first import failed."
    )


OTHER_READER = """
from srl.diagnosis.readers import Reader, register_reader


@register_reader("scratch_other")
class ScratchOther(Reader):
    keys = ("scratch_other",)

    def read(self, ctx):
        return {"scratch_other": len(ctx.steps_)}
"""


def test_one_broken_file_does_not_stop_its_siblings_from_importing(tmp_path):
    _write(tmp_path, "readers", "scratch_steps", READER)
    _write(tmp_path, "readers", "scratch_other", OTHER_READER)
    _write(tmp_path, "readers", "half_written", "raise RuntimeError('half written')\n")
    with pytest.raises(ImportError, match="half_written.py") as excinfo:
        import_plugin_files(tmp_path / "readers", "analysis_scratch.readers")
    assert "scratch_steps" not in str(excinfo.value) and "scratch_other" not in str(excinfo.value), (
        "The error named a working file, not only the broken one."
    )
    assert "scratch_steps" in reader_base.READER_REGISTRY, "A sibling of the broken file was not registered."
    assert "scratch_other" in reader_base.READER_REGISTRY, "A sibling of the broken file was not registered."


def test_a_scratch_reader_cannot_shadow_a_promoted_one(tmp_path):
    _write(tmp_path, "readers", "clash", READER.replace('"scratch_steps"', '"attribution"', 1))
    with pytest.raises(ImportError, match="already registered"):
        import_plugin_files(tmp_path / "readers", "analysis_scratch.readers")


# --- through the analysis scripts ---


def test_a_scratch_reader_runs_through_diagnose(tmp_path):
    sim, trace_dir = run_mixed_verl(tmp_path / "run")
    _write(tmp_path / "plugins", "readers", "scratch_steps", READER)
    result = diagnose.build(sim, trace_dir, readers=["attribution", "scratch_steps"], plugin_dir=tmp_path / "plugins")
    assert result["readers"]["ran"] == ["attribution", "scratch_steps"], result["readers"]
    assert result["scratch_steps"] == len(result["steps"]), "The scratch reader's section is wrong."


def test_without_the_scratch_file_the_reader_is_unknown(tmp_path):
    sim, trace_dir = run_mixed_verl(tmp_path / "run")
    with pytest.raises(KeyError, match="scratch_steps"):
        diagnose.build(sim, trace_dir, readers=["scratch_steps"], plugin_dir=tmp_path / "empty")


def test_a_scratch_figure_is_drawn_when_named(tmp_path):
    sim, trace_dir = run_mixed_verl(tmp_path / "run")
    _write(tmp_path / "plugins", "figures", "scratch_figure", FIGURE)
    diagnose.write(
        sim,
        trace_dir,
        tmp_path / "out",
        {"row_id": "p/arm"},
        "test",
        figures=["scratch_figure"],
        plugin_dir=tmp_path / "plugins",
    )
    written = sorted(path.name for path in (tmp_path / "out" / "figures").iterdir())
    assert written == ["scratch_figure.png"], f"Unexpected figures: {written!r}."


def test_a_scratch_probe_reruns_to_the_same_row(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "driver.py").write_text(DRIVER)
    row = _row(workspace)
    _write(workspace / "plugins", "probes", "scratch_probe", PROBE)

    sim, result, _ = rerun.run(
        row, workspace, workspace / "trace", probes=["scratch_probe"], plugin_dir=workspace / "plugins"
    )
    assert all(ok for _, ok, _ in _fidelity(row, sim, result)), "The scratch probe changed the run."
    rows = list(JsonlStore(workspace / "trace").iter("probe/scratch_probe"))
    assert rows and all(r["event"] == "publish_weights" for r in rows), f"Unexpected records: {rows!r}."


def test_the_default_scratch_location_is_workflow_analysis_experiments(monkeypatch):
    monkeypatch.delenv(identity.ENV_ROOT, raising=False)
    fresh = _load("diagnose_scratch_default", ROOT / "workflow" / "analysis" / "scripts" / "diagnose.py")
    assert fresh.SCRATCH == identity.ROOT / "workflow" / "analysis" / "experiments", fresh.SCRATCH


def test_the_default_scratch_location_follows_the_code_root(tmp_path, monkeypatch):
    monkeypatch.setenv(identity.ENV_ROOT, str(tmp_path))
    started_in_tmp = _load("diagnose_scratch_code_root", ROOT / "workflow" / "analysis" / "scripts" / "diagnose.py")
    assert started_in_tmp.SCRATCH == tmp_path / "workflow" / "analysis" / "experiments", started_in_tmp.SCRATCH
