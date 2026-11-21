"""prepare_side.py: one side's build, as a standalone CLI that can run on its own workspace's code."""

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
    # `prepare.py`'s tests build a row-based side directly too, for the same reason: `prepare.py`
    # itself always runs a row through a real pinned subprocess, which a hand-built row carrying
    # this suite's sentinel fingerprint cannot resolve.
    summary_path = _row_summary(tmp_path)
    out = tmp_path / "side"
    args = argparse.Namespace(row=f"{summary_path}#r1", script=None, output=None, bundle_source=None,
                               override=[], out=out)
    side = prepare_side.build_side(args, root=tmp_path)
    assert side["replayable"] is True
    assert side["script"] is None
    assert Path(side["bundle"], "brief.json").is_file()
    # Regression: `_build_from_row` once passed `out_dir` itself to `rerun.run` as the trace
    # directory, while the rest of `build_side` (including `_ensure_brief`) always reads
    # `out_dir / "logs"`. That silently produced an empty brief (0 windows), because the streams
    # landed one directory up from where everything else looked for them.
    brief = json.loads(Path(side["bundle"], "brief.json").read_text())
    assert len(brief["windows"]) > 0, "The re-run's streams were not found where the brief was built from."


def test_a_side_records_a_fingerprint_not_a_commit(tmp_path):
    bundle_dir = _make_bundle(tmp_path, "a")
    out = tmp_path / "side"
    prepare_side.main(["--output", str(bundle_dir), "--out", str(out)])
    side = json.loads((out / "side.json").read_text())
    assert "fingerprint" in side and "commit" not in side


def test_a_side_not_started_by_workspace_run_and_whose_bundle_has_no_code_identity_records_no_fingerprint(
    tmp_path, monkeypatch
):
    """The test suite's own `SIMRL_CODE_FINGERPRINT` sentinel (set once for the whole session, see
    `conftest.py`) would otherwise land in every manifest `_make_bundle` writes, masking the
    no-fingerprint case this test means to cover. Clearing it here means the manifest this bundle
    gets carries no code identity either, so this exercises a real "nobody recorded a fingerprint
    anywhere" side, not merely "this invocation was not pinned".
    """
    monkeypatch.delenv(prepare_side.identity.ENV_FINGERPRINT, raising=False)
    bundle_dir = _make_bundle(tmp_path, "a")
    out = tmp_path / "side"
    prepare_side.main(["--output", str(bundle_dir), "--out", str(out)])
    side = json.loads((out / "side.json").read_text())
    assert side["fingerprint"] is None


def test_a_reused_outputs_own_manifest_fingerprint_wins_over_this_invocations_own_code(tmp_path):
    """Fix for the final-review Important issue: an `--output` bundle built earlier, possibly
    under different code, keeps its own provenance. `identity.launched_identity()` describes only
    the tree *this* `prepare_side.py` call runs in, which for a reused bundle is not necessarily
    the code that produced its contents. The manifest's own `code.fingerprint` must win, even
    though this invocation itself is not pinned at all (no `SIMRL_CODE_ROOT`, per the autouse
    `unpinned_tree` fixture), which proves the manifest is read instead of `launched_identity()`
    ever being consulted.
    """
    bundle_dir = _make_bundle(tmp_path, "a")
    manifest_path = bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["code"]["fingerprint"] = "deadbeef" * 5
    manifest_path.write_text(json.dumps(manifest))
    out = tmp_path / "side"
    prepare_side.main(["--output", str(bundle_dir), "--out", str(out)])
    side = json.loads((out / "side.json").read_text())
    assert side["fingerprint"] == manifest["code"]["fingerprint"]


def test_a_side_with_an_existing_brief_is_not_rebuilt(tmp_path, monkeypatch):
    bundle_dir = _make_bundle(tmp_path, "a")
    prepare_side._ensure_brief(bundle_dir)
    original = (bundle_dir / "brief.json").read_text()

    def _boom(*a, **k):
        raise AssertionError("build_brief must not run again")

    monkeypatch.setattr("srl.telemetry.brief.brief.build_brief", _boom)
    prepare_side._ensure_brief(bundle_dir)
    assert (bundle_dir / "brief.json").read_text() == original


def test_a_raw_bundle_with_no_bundle_source_is_refused(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    with pytest.raises(ValueError, match="Pass a bundle source"):
        prepare_side._build_from_bundle(raw_dir, None, tmp_path / "out")
