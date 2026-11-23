"""A summary row must carry enough to re-run exactly itself."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE = {"fingerprint": "abc", "srl_file": "/tree/srl/__init__.py"}


def _load():
    path = ROOT / "workflow" / "validate" / "scripts" / "rerunspec.py"
    spec = importlib.util.spec_from_file_location("rerunspec", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["rerunspec"] = module
    spec.loader.exec_module(module)
    return module


def test_row_id_joins_point_and_arm():
    assert _load().row_id("p256_n2", "control") == "p256_n2/control"


def test_rerun_script_path_is_repo_relative():
    module = _load()
    field = module.rerun_field(ROOT / "workflow" / "validate" / "experiments" / "smoke.py", {"cap": 0}, ROOT)
    assert field["script"] == "workflow/validate/experiments/smoke.py", f"Unexpected script path: {field!r}."
    assert field["spec"] == {"cap": 0}, f"Unexpected spec: {field!r}."


def test_an_absolute_path_outside_the_repo_is_refused():
    module = _load()
    with pytest.raises(ValueError, match="outside the repository"):
        module.rerun_field(Path("/tmp/elsewhere.py"), {}, ROOT)


def test_attach_adds_row_id_and_rerun_to_every_row():
    module = _load()
    rows = [{"point": "p1", "arm": "control"}, {"point": "p1", "arm": "treatment"}]
    out = module.attach(
        rows,
        ROOT / "workflow" / "validate" / "experiments" / "smoke.py",
        {"p1/control": {"cap": 0}, "p1/treatment": {"cap": 32}},
        ROOT,
        CODE,
    )
    assert [row["row_id"] for row in out] == ["p1/control", "p1/treatment"], f"Unexpected row ids: {out!r}."
    assert out[1]["rerun"]["spec"] == {"cap": 32}, f"Unexpected rerun spec: {out[1]!r}."
    assert all(row["rerun"]["script"].startswith("workflow/validate/") for row in out), (
        f"A rerun script path escaped workflow/validate/: {out!r}."
    )
    assert all(row["code"] == CODE for row in out), f"A row lost its code identity: {out!r}."


def test_attach_refuses_a_row_with_no_spec():
    module = _load()
    with pytest.raises(KeyError, match="p1/treatment"):
        module.attach(
            [{"point": "p1", "arm": "treatment"}],
            ROOT / "workflow" / "validate" / "experiments" / "smoke.py",
            {},
            ROOT,
            CODE,
        )


def test_attach_refuses_an_identity_that_is_not_from_a_launched_run():
    module = _load()
    smoke = ROOT / "workflow" / "validate" / "experiments" / "smoke.py"
    with pytest.raises(ValueError, match="launched_identity"):
        module.attach([{"point": "p1", "arm": "a"}], smoke, {"p1/a": {}}, ROOT, {})


def test_a_row_carries_a_rerun_field_and_a_fingerprint():
    module = _load()
    smoke = ROOT / "workflow/validate/experiments/smoke.py"
    rows = [{"point": "p", "arm": "a"}]
    out = module.attach(rows, smoke, {"p/a": {"n": 1}}, ROOT, {"fingerprint": "abc123"})
    assert out[0]["rerun"] == {
        "script": "workflow/validate/experiments/smoke.py",
        "script_sha256": hashlib.sha256(smoke.read_bytes()).hexdigest(),
        "spec": {"n": 1},
    }
    assert out[0]["code"] == {"fingerprint": "abc123"}


def test_the_driver_hash_is_of_the_file_bytes(tmp_path):
    module = _load()
    driver = tmp_path / "driver.py"
    driver.write_text("print(1)\n")
    first = module.rerun_field(driver, {}, tmp_path)["script_sha256"]
    driver.write_text("print(2)\n")
    second = module.rerun_field(driver, {}, tmp_path)["script_sha256"]
    assert first == hashlib.sha256(b"print(1)\n").hexdigest(), first
    assert first != second, "Two contents of one path gave one driver hash."


def test_a_missing_driver_is_refused(tmp_path):
    module = _load()
    with pytest.raises(FileNotFoundError):
        module.rerun_field(tmp_path / "absent.py", {}, tmp_path)


def test_attach_refuses_rows_with_no_fingerprint():
    module = _load()
    with pytest.raises(ValueError, match="fingerprint"):
        module.attach(
            [{"point": "p", "arm": "a"}],
            ROOT / "workflow/validate/experiments/smoke.py",
            {"p/a": {}},
            ROOT,
            {"commit": "abc123"},
        )
