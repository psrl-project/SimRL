"""The arm selection of the smoke experiment, which a comparison across workspaces runs one side at a time."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "workflow" / "validate" / "experiments" / "smoke.py"
    spec = importlib.util.spec_from_file_location("validate_smoke", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["validate_smoke"] = module
    spec.loader.exec_module(module)
    return module


smoke = _load()


def test_no_flag_runs_every_arm():
    args = smoke._parse([])
    assert args.arms is None and args.rows_out is None, args


def test_arms_and_rows_out_select_one_side(tmp_path):
    args = smoke._parse(["--arms", "treatment", "--rows-out", str(tmp_path / "rows.json")])
    assert args.arms == ["treatment"] and args.rows_out == tmp_path / "rows.json", args


def test_arms_without_rows_out_is_refused():
    with pytest.raises(SystemExit):
        smoke._parse(["--arms", "control"])


def test_rows_out_without_arms_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        smoke._parse(["--rows-out", str(tmp_path / "rows.json")])


def test_an_unknown_arm_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        smoke._parse(["--arms", "nope", "--rows-out", str(tmp_path / "rows.json")])


def test_points_name_what_judge_needs():
    assert smoke.POINTS == {
        smoke.POINT["name"]: {"n_versions": smoke.POINT["n_versions"], "batch_size": smoke.POINT["batch"]}
    }
