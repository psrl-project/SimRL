"""The set-level gates: same code (G5) and same driver."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "workflow" / "validate" / "scripts" / "gates.py"
    spec = importlib.util.spec_from_file_location("gates", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["gates"] = module
    spec.loader.exec_module(module)
    return module


gates = _load()


def _row(row_id, fingerprint):
    return {"row_id": row_id, "code": {"fingerprint": fingerprint}}


def test_rows_on_the_same_fingerprint_pass():
    gate = gates.gate_same_code([_row("p/a", "a" * 40), _row("p/b", "a" * 40)])
    assert gate.ok and gate.name == "same_code", gate


def test_rows_on_different_fingerprints_fail_and_name_the_rows():
    gate = gates.gate_same_code([_row("p/a", "a" * 40), _row("p/b", "b" * 40)])
    assert not gate.ok and "p/a" in gate.detail and "p/b" in gate.detail, gate


def test_a_row_without_a_code_identity_fails():
    gate = gates.gate_same_code([_row("p/a", "a" * 40), {"row_id": "p/b"}])
    assert not gate.ok and "p/b" in gate.detail, gate


def test_no_rows_fails():
    gate = gates.gate_same_code([])
    assert not gate.ok and "no rows" in gate.detail, gate


def test_rows_whose_fingerprint_is_the_empty_string_have_no_code_identity():
    gate = gates.gate_same_code([_row("p/a", ""), _row("p/b", "")])
    assert not gate.ok and "no code identity" in gate.detail, gate


def test_g5_reports_the_shared_fingerprint():
    gate = gates.gate_same_code([_row("p/a", "abc123"), _row("p/b", "abc123")])
    assert gate.ok and "abc123"[:12] in gate.detail, gate


def test_g5_fails_on_a_row_that_records_only_the_retired_commit_field():
    """An old summary.json is not comparable, and must fail rather than read as identity-free."""
    gate = gates.gate_same_code([{"row_id": "p/a", "code": {"commit": "abc123"}}])
    assert not gate.ok and "no code identity" in gate.detail, gate


def _driven(row_id, sha):
    return {"row_id": row_id, "rerun": {"script": "workflow/validate/experiments/x.py", "script_sha256": sha}}


def test_rows_from_one_driver_pass():
    gate = gates.gate_same_driver([_driven("p/a", "d" * 64), _driven("p/b", "d" * 64)])
    assert gate.ok and gate.name == "same_driver" and ("d" * 12) in gate.detail, gate


def test_rows_from_two_drivers_fail_and_name_the_rows():
    gate = gates.gate_same_driver([_driven("p/a", "d" * 64), _driven("p/b", "e" * 64)])
    assert not gate.ok and "p/a" in gate.detail and "p/b" in gate.detail, gate


def test_a_row_without_a_driver_hash_fails():
    gate = gates.gate_same_driver([_driven("p/a", "d" * 64), {"row_id": "p/b", "rerun": {"script": "x.py"}}])
    assert not gate.ok and "p/b" in gate.detail, gate


def test_no_rows_fail_the_driver_gate():
    gate = gates.gate_same_driver([])
    assert not gate.ok and "no rows" in gate.detail, gate
