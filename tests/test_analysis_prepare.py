"""prepare.py: any bundle kind ends up with a brief and a plot. Two bundles get a diff.json."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from diagnosis_fixtures import run_mixed

from srl.telemetry.manifest import write_manifest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "workflow" / "analysis" / "scripts" / "prepare.py"
    spec = importlib.util.spec_from_file_location("prepare", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["prepare"] = module
    spec.loader.exec_module(module)
    return module


prepare_mod = _load()


def _make_bundle(tmp_path, name, span_s=50.0):
    bundle_dir = tmp_path / name
    run_mixed(bundle_dir)
    write_manifest(bundle_dir, source="sim", level="full", config=None, n_instances=1, span_s=span_s, gated=None)
    return bundle_dir


def _args(**over):
    base = dict(row=None, script=None, bundle=None, bundle_source=None, override=[],
                ref_row=None, ref_script=None, ref_bundle=None, ref_bundle_source=None, ref_override=[],
                expect=None, out=None)
    base.update(over)
    return argparse.Namespace(**base)


def test_an_existing_bundle_is_used_in_place_and_gains_a_brief_and_a_plot(tmp_path):
    bundle_dir = _make_bundle(tmp_path, "a")
    session = prepare_mod.prepare(_args(bundle=bundle_dir, out=tmp_path / "session1"))
    assert session["bundle"] == str(bundle_dir)
    assert (bundle_dir / "brief.json").is_file()
    assert (bundle_dir / "plots" / "instance_load.png").is_file()
    assert session["bundle_replayable"] is True
    assert session["ref_bundle"] is None and session["diff"] is None


def test_a_bundle_with_an_existing_brief_is_not_rebuilt(tmp_path, monkeypatch):
    bundle_dir = _make_bundle(tmp_path, "a")
    prepare_mod._ensure_brief(bundle_dir)
    original = (bundle_dir / "brief.json").read_text()

    def _boom(*a, **k):
        raise AssertionError("build_brief must not run again")

    monkeypatch.setattr("srl.telemetry.brief.brief.build_brief", _boom)
    prepare_mod._ensure_brief(bundle_dir)
    assert (bundle_dir / "brief.json").read_text() == original


def test_a_raw_bundle_with_no_bundle_source_is_refused(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    with pytest.raises(ValueError, match="Pass a bundle source"):
        prepare_mod._build_from_bundle(raw_dir, None, tmp_path / "out")


def test_two_bundles_produce_a_diff_and_a_complete_session(tmp_path):
    a = _make_bundle(tmp_path, "a")
    b = _make_bundle(tmp_path, "b", span_s=60.0)
    out = tmp_path / "session"
    session = prepare_mod.prepare(_args(bundle=a, ref_bundle=b, out=out))
    assert session["ref_bundle"] == str(b)
    assert session["ref_bundle_replayable"] is True
    diff = json.loads((out / "diff.json").read_text())
    assert diff["run"]["span_s"]["a"] == 50.0 and diff["run"]["span_s"]["b"] == 60.0
    assert json.loads((out / "session.json").read_text()) == session


def test_an_expect_string_is_written_verbatim(tmp_path):
    bundle_dir = _make_bundle(tmp_path, "a")
    out = tmp_path / "session"
    session = prepare_mod.prepare(_args(bundle=bundle_dir, expect="throughput should not regress", out=out))
    assert Path(session["expect"]).read_text() == "throughput should not regress"


def test_an_expect_string_longer_than_a_filename_does_not_crash(tmp_path):
    bundle_dir = _make_bundle(tmp_path, "a")
    out = tmp_path / "session"
    long_text = "the span should not regress " * 20  # well past NAME_MAX (255 bytes on ext4)
    session = prepare_mod.prepare(_args(bundle=bundle_dir, expect=long_text, out=out))
    assert Path(session["expect"]).read_text() == long_text


def test_an_expect_file_path_is_read_not_copied_verbatim(tmp_path):
    expect_file = tmp_path / "expect_source.txt"
    expect_file.write_text("the KV gate should bind in every window")
    bundle_dir = _make_bundle(tmp_path, "a")
    out = tmp_path / "session"
    session = prepare_mod.prepare(_args(bundle=bundle_dir, expect=str(expect_file), out=out))
    assert Path(session["expect"]).read_text() == "the KV gate should bind in every window"


def test_a_converted_real_bundle_is_not_replayable(tmp_path):
    # A psrl-sourced bundle: write_manifest with source="psrl" directly, bypassing the real
    # converter (covered by Stage 1's own tests), to check prepare's own replayable flag.
    bundle_dir = tmp_path / "real"
    bundle_dir.mkdir()
    (bundle_dir / "logs").mkdir()
    write_manifest(bundle_dir, source="psrl", level=None, config=None, n_instances=1, span_s=10.0, gated=None)
    session = prepare_mod.prepare(_args(bundle=bundle_dir, out=tmp_path / "session"))
    assert session["bundle_replayable"] is False
