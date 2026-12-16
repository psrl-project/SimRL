"""A re-run or a zoom refuses to run a recorded row or bundle on different code."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from workspace_fixtures import identity

from srl.telemetry.manifest import write_manifest

ROOT = Path(__file__).resolve().parents[1]
ROW = {"row_id": "p/arm", "rerun": {"script": "driver.py", "spec": {}}}


def _load(name: str):
    path = ROOT / "workflow" / "analysis" / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"code_identity_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rerun = _load("rerun")
zoom_mod = _load("zoom")


def _bundle(tmp_path: Path, mutate) -> Path:
    bundle = tmp_path / "bundle"
    (bundle / "logs").mkdir(parents=True)
    write_manifest(
        bundle,
        source="sim",
        level="full",
        config={"script": "driver.py", "spec": {}},
        n_instances=1,
        span_s=1.0,
        gated=None,
    )
    manifest = json.loads((bundle / "manifest.json").read_text())
    mutate(manifest)
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    return bundle


def _sentinel_driver(root: Path) -> Path:
    """Write a driver that leaves a sentinel file when it is imported, and return the sentinel's path."""
    sentinel = root / "driver_was_imported"
    (root / "driver.py").write_text(f"from pathlib import Path\n\nPath({str(sentinel)!r}).write_text('imported')\n")
    return sentinel


def test_a_rerun_refuses_a_row_with_no_code_identity(tmp_path):
    sentinel = _sentinel_driver(tmp_path)
    with pytest.raises(identity.CodeMismatch, match="no code identity"):
        rerun.run(ROW, tmp_path, tmp_path / "trace")
    assert not sentinel.exists(), "A refused re-run imported the driver."
    assert not (tmp_path / "trace").exists(), "A refused re-run left a trace directory behind."


def test_a_rerun_refuses_a_row_recorded_on_other_code(tmp_path):
    sentinel = _sentinel_driver(tmp_path)
    row = {**ROW, "code": {"fingerprint": "0" * 64}}
    with pytest.raises(identity.CodeMismatch, match="changed after that output was produced"):
        rerun.run(row, tmp_path, tmp_path / "trace")
    assert not sentinel.exists(), "A refused re-run imported the driver."
    assert not (tmp_path / "trace").exists(), "A refused re-run left a trace directory behind."


def test_a_zoom_refuses_a_bundle_recorded_on_other_code(tmp_path):
    bundle = _bundle(tmp_path, lambda manifest: manifest["code"].update(fingerprint="0" * 64))
    with pytest.raises(identity.CodeMismatch, match="changed after that output was produced"):
        zoom_mod.zoom(bundle, tmp_path / "out", window=0, root=tmp_path)


def test_a_zoom_refuses_a_bundle_with_no_code_identity(tmp_path):
    bundle = _bundle(tmp_path, lambda manifest: manifest.pop("code"))
    with pytest.raises(identity.CodeMismatch, match="no code identity"):
        zoom_mod.zoom(bundle, tmp_path / "out", window=0, root=tmp_path)


@pytest.mark.parametrize("source", ["verl", "sim"])
def test_a_bundle_that_cannot_be_zoomed_says_so_before_its_code_is_compared(tmp_path, source):
    def mutate(manifest):
        manifest["code"]["fingerprint"] = "0" * 64
        manifest["source"] = source
        manifest["config"] = None

    bundle = _bundle(tmp_path, mutate)
    with pytest.raises(zoom_mod.NotZoomable):
        zoom_mod.zoom(bundle, tmp_path / "out", window=0, root=tmp_path)


PINNED_DRIVER = "raise RuntimeError('the pinned driver ran')\n"


def _launched_in(monkeypatch, pinned: Path) -> None:
    """Make this process look started by `workspace run` in `pinned`, which holds a driver that fails recognisably."""
    pinned.mkdir()
    (pinned / "driver.py").write_text(PINNED_DRIVER)
    monkeypatch.setenv(identity.ENV_ROOT, str(pinned))


def test_a_rerun_loads_its_driver_from_the_pinned_tree(tmp_path, monkeypatch):
    _launched_in(monkeypatch, tmp_path / "pinned")
    monkeypatch.setattr(identity, "same_code", lambda recorded, what: None)
    (tmp_path / "elsewhere").mkdir()
    with pytest.raises(RuntimeError, match="the pinned driver ran"):
        rerun.run(ROW, tmp_path / "elsewhere", tmp_path / "trace")


def test_a_zoom_rebuilds_from_the_driver_in_the_pinned_tree(tmp_path, monkeypatch):
    _launched_in(monkeypatch, tmp_path / "pinned")
    (tmp_path / "elsewhere").mkdir()
    with pytest.raises(RuntimeError, match="the pinned driver ran"):
        zoom_mod._rebuild_from_script({"script": "driver.py", "spec": {}}, tmp_path / "elsewhere")
