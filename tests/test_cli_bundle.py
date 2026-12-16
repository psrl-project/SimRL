"""srl-bundle: brief, diff, convert."""

import json
import sys

from diagnosis_fixtures import run_mixed, run_single_request

from srl.telemetry.brief.brief import build_brief, read_brief
from srl.telemetry.brief.diff import brief_diff
from srl.telemetry.manifest import read_manifest
from srl.telemetry.store import JsonlStore


def test_brief_subcommand_writes_brief_json(tmp_path, monkeypatch, capsys):
    import srl.cli.bundle as bundle

    run_mixed(tmp_path)
    monkeypatch.setattr(sys, "argv", ["srl-bundle", "brief", str(tmp_path)])
    bundle.main()
    brief = read_brief(tmp_path)
    assert brief["windows"]
    assert "window" in capsys.readouterr().out.lower()


def test_diff_subcommand_prints_a_level_mismatch_flag(tmp_path, monkeypatch, capsys):
    import srl.cli.bundle as bundle

    run_mixed(tmp_path / "a")
    run_mixed(tmp_path / "b")
    monkeypatch.setattr(sys, "argv", ["srl-bundle", "diff", str(tmp_path / "a"), str(tmp_path / "b")])
    bundle.main()
    out = capsys.readouterr().out
    assert "level_mismatch" in out


def test_diff_subcommand_passes_a_and_b_in_the_given_order(tmp_path, monkeypatch, capsys):
    import srl.cli.bundle as bundle

    run_mixed(tmp_path / "a")
    run_single_request(tmp_path / "b")
    brief_a = build_brief(JsonlStore(tmp_path / "a" / "logs"))
    brief_b = build_brief(JsonlStore(tmp_path / "b" / "logs"))
    expected_ab = brief_diff(brief_a, brief_b)["run"]["span_s"]["relative"]
    expected_ba = brief_diff(brief_b, brief_a)["run"]["span_s"]["relative"]
    assert expected_ab != expected_ba

    monkeypatch.setattr(sys, "argv", ["srl-bundle", "diff", str(tmp_path / "a"), str(tmp_path / "b")])
    bundle.main()
    printed_ab = json.loads(capsys.readouterr().out)
    assert printed_ab["run"]["span_s"]["relative"] == expected_ab

    monkeypatch.setattr(sys, "argv", ["srl-bundle", "diff", str(tmp_path / "b"), str(tmp_path / "a")])
    bundle.main()
    printed_ba = json.loads(capsys.readouterr().out)
    assert printed_ba["run"]["span_s"]["relative"] == expected_ba


def test_convert_subcommand_writes_a_manifest_without_plotting(tmp_path):
    # Reuse the same PSRL log fixture tests/test_psrl_log.py builds. Import its `_build_log_dir` helper.
    from test_psrl_log import _build_log_dir

    import srl.cli.bundle as bundle

    log_dir = _build_log_dir(tmp_path)
    out_dir = tmp_path / "bundle"
    bundle.main(["convert", "psrl", str(log_dir), str(out_dir)])
    manifest = read_manifest(out_dir)
    assert manifest["source"] == "psrl"
    assert not (out_dir / "plots").exists()
