"""A bundle says what produced it and what it holds."""

import json

import pytest

from srl.simulator.breakpoint import code_fingerprint
from srl.telemetry.manifest import CODE_COMMIT_ENV, SCHEMA, read_manifest, write_manifest
from srl.telemetry.store import JsonlStore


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


def test_the_manifest_records_the_code_it_was_written_under(tmp_path, monkeypatch):
    monkeypatch.setenv(CODE_COMMIT_ENV, "abc123")
    bundle = _bundle(tmp_path)
    write_manifest(bundle, source="sim", level="full", config=None, n_instances=1, span_s=1.0, gated=None)
    code = read_manifest(bundle)["code"]
    assert code == {"commit": "abc123", "srl_sha256": code_fingerprint()}


def test_a_manifest_outside_a_pinned_run_has_no_commit(tmp_path, monkeypatch):
    monkeypatch.delenv(CODE_COMMIT_ENV, raising=False)
    bundle = _bundle(tmp_path)
    write_manifest(bundle, source="sim", level="full", config=None, n_instances=1, span_s=1.0, gated=None)
    assert read_manifest(bundle)["code"]["commit"] is None
