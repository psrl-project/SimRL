"""prepare_side.py: one side's build, as a standalone CLI that can run pinned to its own commit."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from test_analysis_prepare import DRIVER, _make_bundle, _row_summary  # noqa: F401  (DRIVER used by _row_summary)

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "workflow" / "analysis" / "scripts" / "prepare_side.py"
    spec = importlib.util.spec_from_file_location("prepare_side", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["prepare_side"] = module
    spec.loader.exec_module(module)
    return module


prepare_side = _load()


def test_a_side_built_from_a_bundle_records_the_bundle_and_its_replayability(tmp_path):
    bundle_dir = _make_bundle(tmp_path, "a")
    out = tmp_path / "side"
    prepare_side.main(["--output", str(bundle_dir), "--out", str(out)])
    side = json.loads((out / "side.json").read_text())
    assert side["bundle"] == str(bundle_dir)
    assert side["replayable"] is False
    assert side["script"] is None


def test_a_side_given_both_a_script_and_an_output_uses_the_output_and_records_the_script(tmp_path):
    """Output is authoritative. The script is read, never re-run."""
    bundle_dir = _make_bundle(tmp_path, "a")
    script = tmp_path / "run.sh"
    script.write_text("echo this must not run; exit 1\n")
    out = tmp_path / "side"
    prepare_side.main(["--script", str(script), "--output", str(bundle_dir), "--out", str(out)])
    side = json.loads((out / "side.json").read_text())
    assert side["bundle"] == str(bundle_dir)
    assert side["script"] == str(script)


def test_a_side_needs_at_least_one_of_a_script_an_output_and_a_row(tmp_path):
    with pytest.raises(SystemExit):
        prepare_side.main(["--out", str(tmp_path / "side")])


def test_a_side_built_from_a_row_is_replayable_and_records_no_script(tmp_path):
    # `main()` has no --root flag, so it always resolves a row's driver script against the real
    # repository root. Call `build_side` directly with `root=tmp_path` instead, the way
    # `test_analysis_prepare.py` passes `root=tmp_path` to `prepare()` for the same reason.
    summary_path = _row_summary(tmp_path)
    out = tmp_path / "side"
    args = argparse.Namespace(row=f"{summary_path}#r1", script=None, output=None, bundle_source=None,
                               override=[], out=out)
    side = prepare_side.build_side(args, root=tmp_path)
    assert side["replayable"] is True
    assert side["script"] is None
    assert Path(side["bundle"], "brief.json").is_file()


def test_a_side_not_started_by_pin_records_no_commit(tmp_path):
    bundle_dir = _make_bundle(tmp_path, "a")
    out = tmp_path / "side"
    prepare_side.main(["--output", str(bundle_dir), "--out", str(out)])
    side = json.loads((out / "side.json").read_text())
    assert side["commit"] is None
