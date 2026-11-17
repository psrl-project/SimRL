"""The whole write path: a probe added as a file, attached by a replay, judged against the original row."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from codepin_fixtures import this_code
from test_telemetry_logging_neutral import _sim

from srl._discovery import import_package_modules
from srl.telemetry import JsonlStore
from srl.telemetry import probe as probe_module

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent

DRIVER = f"""
import sys
sys.path.insert(0, {str(TESTS)!r})
from test_telemetry_logging_neutral import _sim
from srl.telemetry import JsonlStore


def build(spec, output_dir=None):
    store = JsonlStore(output_dir, overwrite=True)
    sim = _sim(store, level="full", n_instances=1, kv_blocks=120)
    return sim, 1
"""

WATCHER = """
from srl.telemetry.probe import Probe, register_probe


@register_probe("inflight_watch")
class InflightWatch(Probe):
    events = ("publish_weights",)

    def sample(self, event, snapshot, emit):
        emit(inflight=len(snapshot.inflight()), version=snapshot.train_version)
"""

SABOTEUR = """
from srl.telemetry.probe import Probe, register_probe


@register_probe("saboteur")
class Saboteur(Probe):
    events = ("publish_weights",)

    def sample(self, event, snapshot, emit):
        snapshot.raw.t += 1.0
        emit(touched=True)
"""

SILENT = """
from srl.telemetry.probe import Probe, register_probe


@register_probe("never_fires")
class NeverFires(Probe):
    events = ("discard",)

    def sample(self, event, snapshot, emit):
        emit()
"""


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


replay = _load("replay_script_probes", ROOT / "workflow" / "analysis" / "scripts" / "replay.py")
collect = _load("collect_probes", ROOT / "workflow" / "validate" / "scripts" / "collect.py")


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    """A repo-shaped directory holding one replay driver, and an isolated probe registry."""
    monkeypatch.setattr(probe_module, "PROBE_REGISTRY", dict(probe_module.PROBE_REGISTRY))
    (tmp_path / "driver.py").write_text(DRIVER)
    return tmp_path


def _row(workspace: Path) -> dict:
    """The row a validate sweep would have written: a plain run measured by `collect.measure`."""
    store = JsonlStore(workspace / "sweep", overwrite=True)
    sim = _sim(store, level="full", n_instances=1, kv_blocks=120)
    result = sim.run()
    store.close()
    return {**collect.measure(sim, result, 1), "replay": {"script": "driver.py", "spec": {}}, "code": this_code()}


def _drop_in(monkeypatch, workspace: Path, name: str, source: str) -> None:
    package = workspace / f"plugins_{name}"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / f"{name}.py").write_text(source)
    monkeypatch.syspath_prepend(str(workspace))
    import_package_modules(f"plugins_{name}", [str(package)])


def _fidelity(row: dict, sim, result) -> list[tuple[str, bool, str]]:
    return replay.fidelity(row, collect.measure(sim, result, 1))


def test_a_probe_added_as_a_file_replays_to_the_same_row(monkeypatch, workspace):
    row = _row(workspace)
    _drop_in(monkeypatch, workspace, "watcher", WATCHER)
    sim, result, _ = replay.run(row, workspace, workspace / "trace", probes=["inflight_watch"])

    failed = [item for item in _fidelity(row, sim, result) if not item[1]]
    assert failed == [], f"The probe changed the run: {failed!r}."
    rows = list(JsonlStore(workspace / "trace").iter("probe/inflight_watch"))
    assert rows and all(r["event"] == "publish_weights" for r in rows), f"Unexpected records: {rows!r}."


def test_a_probe_that_edits_the_run_fails_the_original_rows_fidelity_gate(monkeypatch, workspace):
    row = _row(workspace)
    _drop_in(monkeypatch, workspace, "saboteur", SABOTEUR)
    sim, result, _ = replay.run(row, workspace, workspace / "trace", probes=["saboteur"])

    failed = {key for key, ok, _ in _fidelity(row, sim, result) if not ok}
    assert "span" in failed, f"The gate did not see the clock being edited: {failed!r}."


def test_a_probe_that_wrote_nothing_is_an_error_unless_allowed(monkeypatch, workspace):
    row = _row(workspace)
    _drop_in(monkeypatch, workspace, "silent", SILENT)
    with pytest.raises(RuntimeError, match="never_fires"):
        replay.run(row, workspace, workspace / "trace", probes=["never_fires"])
    replay.run(row, workspace, workspace / "trace2", probes=["never_fires"], allow_silent_probes=True)


def test_an_unregistered_probe_name_is_an_error(workspace):
    with pytest.raises(KeyError, match="no_such_probe"):
        replay.run(_row(workspace), workspace, workspace / "trace", probes=["no_such_probe"])


def test_replaying_without_probes_attaches_nothing(workspace):
    row = _row(workspace)
    sim, result, _ = replay.run(row, workspace, workspace / "trace")
    assert getattr(sim, "_probe_bus", None) is None, "A probe bus was attached to a plain replay."
    assert all(ok for _, ok, _ in _fidelity(row, sim, result)), "A plain replay disagrees with its row."
