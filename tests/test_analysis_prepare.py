"""prepare.py: any bundle kind ends up with a brief and a plot. Two bundles get a diff.json."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from diagnosis_fixtures import run_mixed
from pin_fixtures import this_code
from test_telemetry_logging_neutral import _sim

from srl.simulator.measure import gated_values
from srl.telemetry import JsonlStore
from srl.telemetry.manifest import read_manifest, write_manifest

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent


def _load():
    path = ROOT / "workflow" / "analysis" / "scripts" / "prepare.py"
    spec = importlib.util.spec_from_file_location("prepare", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["prepare"] = module
    spec.loader.exec_module(module)
    return module


prepare_mod = _load()


def _make_bundle(tmp_path, name, span_s=50.0, config=None):
    bundle_dir = tmp_path / name
    run_mixed(bundle_dir)
    write_manifest(bundle_dir, source="sim", level="full", config=config, n_instances=1, span_s=span_s, gated=None)
    return bundle_dir


def _args(**over):
    base = dict(row=None, script=None, bundle=None, bundle_source=None, override=[],
                ref_row=None, ref_script=None, ref_bundle=None, ref_bundle_source=None, ref_override=[],
                expect=None, out=None)
    base.update(over)
    return argparse.Namespace(**base)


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


def _row_summary(workspace: Path) -> Path:
    """Write a `summary.json` whose one row replays through a driver like `DRIVER`.

    The row shape a validate sweep would have written: the gated measurements alongside
    `row_id` and `replay`, which is all `prepare.py --row` needs to find and replay it.
    """
    (workspace / "driver.py").write_text(DRIVER)
    store = JsonlStore(workspace / "sweep", overwrite=True)
    sim = _sim(store, level="full", n_instances=1, kv_blocks=120)
    result = sim.run()
    store.close()
    row = {
        **gated_values(sim, result, 1),
        "row_id": "r1",
        "replay": {"script": "driver.py", "spec": {}},
        "code": this_code(),
    }
    summary_path = workspace / "summary.json"
    summary_path.write_text(json.dumps({"rows": [row]}))
    return summary_path


def test_an_existing_bundle_is_used_in_place_and_gains_a_brief_and_a_plot(tmp_path):
    bundle_dir = _make_bundle(tmp_path, "a")
    assert read_manifest(bundle_dir)["config"] is None
    session = prepare_mod.prepare(_args(bundle=bundle_dir, out=tmp_path / "session1"))
    assert session["bundle"] == str(bundle_dir)
    assert (bundle_dir / "brief.json").is_file()
    assert (bundle_dir / "plots" / "instance_load.png").is_file()
    assert session["bundle_replayable"] is False
    assert session["ref_bundle"] is None and session["diff"] is None


def test_a_bundle_whose_manifest_carries_a_config_is_zoomable(tmp_path):
    config = {"script": "driver.py", "spec": {}}
    bundle_dir = _make_bundle(tmp_path, "a", config=config)
    assert read_manifest(bundle_dir)["config"] == config
    session = prepare_mod.prepare(_args(bundle=bundle_dir, out=tmp_path / "session1"))
    assert session["bundle_replayable"] is True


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
    assert read_manifest(b)["config"] is None
    out = tmp_path / "session"
    session = prepare_mod.prepare(_args(bundle=a, ref_bundle=b, out=out))
    assert session["ref_bundle"] == str(b)
    assert session["ref_bundle_replayable"] is False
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
    assert read_manifest(bundle_dir)["source"] == "psrl"
    session = prepare_mod.prepare(_args(bundle=bundle_dir, out=tmp_path / "session"))
    assert session["bundle_replayable"] is False


def test_a_row_build_writes_its_streams_where_the_brief_is_built_from(tmp_path):
    # Regression: `_build_from_row` once passed `out_dir` itself to `replay.run` as the trace
    # directory, while the rest of this function (and `_ensure_brief`/`_ensure_plot`) always reads
    # `out_dir / "logs"`. That silently produced an empty brief (0 windows), because the streams
    # landed one directory up from where everything else looked for them.
    summary_path = _row_summary(tmp_path)
    out = tmp_path / "session"
    session = prepare_mod.prepare(_args(row=f"{summary_path}#r1", out=out), root=tmp_path)
    brief = json.loads(Path(session["bundle"], "brief.json").read_text())
    assert len(brief["windows"]) > 0, "The replay's streams were not found where the brief was built from."
    assert session["bundle_replayable"] is True


def test_a_freshly_built_reference_side_lands_directly_at_out_ref_bundle(tmp_path):
    # Regression: `build_side` once hardcoded its own `<out>/bundle` internally, so a reference
    # side built from a row or a script (not a pre-manifested `--ref-bundle` directory) landed its
    # actual bundle one directory deeper, at `<out>/ref_bundle/bundle`, instead of `<out>/ref_bundle`
    # itself. That silently changed `session.json`'s `ref_bundle` value for this CLI-reachable path.
    summary_path = _row_summary(tmp_path)
    out = tmp_path / "session"
    session = prepare_mod.prepare(
        _args(row=f"{summary_path}#r1", ref_row=f"{summary_path}#r1", out=out), root=tmp_path
    )
    assert session["ref_bundle"] == str(out / "ref_bundle")
    assert Path(session["ref_bundle"], "brief.json").is_file()
