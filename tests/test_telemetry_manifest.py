"""A bundle says what produced it and what it holds."""

import json
from pathlib import Path

import pytest

import srl
from srl.telemetry.manifest import (
    CODE_FINGERPRINT_ENV,
    CODE_ROOT_ENV,
    SCHEMA,
    code_state,
    read_manifest,
    write_manifest,
)
from srl.telemetry.store import JsonlStore

pytestmark = pytest.mark.core


def _bundle(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    for t in range(3):
        store.write("instance/0", t=t)
    store.write("train", t=1.0)
    store.close()
    return tmp_path


def test_the_manifest_counts_every_stream_line(tmp_path):
    bundle = _bundle(tmp_path)
    write_manifest(
        bundle, source="sim", level="standard", config={"a": 1}, n_instances=1, span_s=2.0, gated={"span": 2.0}
    )
    manifest = read_manifest(bundle)
    assert manifest["schema"] == SCHEMA and manifest["source"] == "sim"
    assert manifest["streams"] == {"instance/0": 3, "train": 1}
    assert manifest["telemetry_level"] == "standard" and manifest["gated"] == {"span": 2.0}
    assert set(manifest["git"]) == {"head", "dirty"}


def test_a_real_run_has_no_level_and_names_its_origin(tmp_path):
    bundle = _bundle(tmp_path)
    write_manifest(
        bundle, source="psrl", level=None, config=None, n_instances=1, span_s=2.0, gated=None, origin="/raw/run"
    )
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["telemetry_level"] is None and manifest["origin"] == "/raw/run"


def test_an_unknown_source_is_refused(tmp_path):
    with pytest.raises(ValueError, match="sim, verl, psrl"):
        write_manifest(
            _bundle(tmp_path), source="vllm", level=None, config=None, n_instances=1, span_s=0.0, gated=None
        )


def test_reading_a_directory_without_a_manifest_names_it(tmp_path):
    with pytest.raises(FileNotFoundError, match=str(tmp_path)):
        read_manifest(tmp_path)


def test_the_manifest_records_the_fingerprint_the_run_was_pinned_to(tmp_path, monkeypatch):
    monkeypatch.setenv(CODE_FINGERPRINT_ENV, "abc123")
    bundle = _bundle(tmp_path)
    write_manifest(bundle, source="sim", level="full", config=None, n_instances=1, span_s=1.0, gated=None)
    assert read_manifest(bundle)["code"]["fingerprint"] == "abc123"


def test_a_manifest_outside_a_pinned_run_has_no_fingerprint(tmp_path, monkeypatch):
    monkeypatch.delenv(CODE_FINGERPRINT_ENV, raising=False)
    bundle = _bundle(tmp_path)
    write_manifest(bundle, source="sim", level="full", config=None, n_instances=1, span_s=1.0, gated=None)
    assert read_manifest(bundle)["code"]["fingerprint"] is None


def test_a_pinned_process_whose_srl_is_outside_its_tree_cannot_stamp_a_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setenv(CODE_FINGERPRINT_ENV, "abc123def4567890")
    monkeypatch.setenv(CODE_ROOT_ENV, str(tmp_path / "pinned"))
    with pytest.raises(RuntimeError, match="abc123def456 under .*pinned but srl was imported from"):
        code_state()
    with pytest.raises(RuntimeError, match="did not run on"):
        write_manifest(
            _bundle(tmp_path / "bundle"),
            source="sim",
            level="full",
            config=None,
            n_instances=1,
            span_s=1.0,
            gated=None,
        )


def test_a_pinned_process_whose_srl_is_inside_its_tree_stamps_the_fingerprint(monkeypatch):
    monkeypatch.setenv(CODE_FINGERPRINT_ENV, "abc123")
    root = str(Path(srl.__file__).resolve().parents[1])
    monkeypatch.setenv(CODE_ROOT_ENV, root)
    assert code_state() == {"fingerprint": "abc123", "root": root}


def test_a_process_with_no_pinned_tree_stamps_the_fingerprint_it_is_given(monkeypatch):
    monkeypatch.setenv(CODE_FINGERPRINT_ENV, "abc123")
    monkeypatch.delenv(CODE_ROOT_ENV, raising=False)
    assert code_state() == {"fingerprint": "abc123", "root": None}


def test_a_simulation_in_a_pinned_process_with_foreign_srl_fails_before_it_starts(tmp_path, monkeypatch):
    from omegaconf import OmegaConf

    from srl.cli.main import run_simulate

    monkeypatch.setenv(CODE_FINGERPRINT_ENV, "abc123def4567890")
    monkeypatch.setenv(CODE_ROOT_ENV, str(tmp_path / "pinned"))
    with pytest.raises(RuntimeError, match="did not run on"):
        run_simulate(OmegaConf.create({}))
