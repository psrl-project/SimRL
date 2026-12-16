"""The set-level gates: same code (G5) and same driver."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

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


def _placed(row_id, arm, fingerprint, root):
    return {"row_id": row_id, "arm": arm, "code": {"fingerprint": fingerprint, "root": str(root)}}


def test_two_arms_in_one_workspace_with_two_fingerprints_fail(tmp_path):
    rows = [
        _placed("p/control", "control", "a" * 40, tmp_path),
        _placed("p/treatment", "treatment", "b" * 40, tmp_path),
    ]
    gate = gates.gate_same_code(rows, {"control": tmp_path, "treatment": tmp_path})
    assert not gate.ok and "p/control" in gate.detail and "p/treatment" in gate.detail, gate


def test_two_arms_declared_in_two_workspaces_with_two_fingerprints_pass(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    rows = [_placed("p/control", "control", "a" * 40, a), _placed("p/treatment", "treatment", "b" * 40, b)]
    gate = gates.gate_same_code(rows, {"control": a, "treatment": b})
    assert gate.ok, gate
    assert ("a" * 12) in gate.detail and ("b" * 12) in gate.detail, gate


def test_one_arm_spread_over_two_fingerprints_in_its_workspace_fails(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    rows = [
        _placed("p1/control", "control", "a" * 40, a),
        _placed("p2/control", "control", "c" * 40, a),
        _placed("p1/treatment", "treatment", "b" * 40, b),
    ]
    gate = gates.gate_same_code(rows, {"control": a, "treatment": b})
    assert not gate.ok and "p1/control" in gate.detail and "p2/control" in gate.detail, gate


def test_a_row_outside_its_declared_workspace_fails(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    rows = [_placed("p/control", "control", "a" * 40, a), _placed("p/treatment", "treatment", "b" * 40, a)]
    gate = gates.gate_same_code(rows, {"control": a, "treatment": b})
    assert not gate.ok and "p/treatment" in gate.detail and "outside" in gate.detail, gate


def test_a_row_whose_arm_has_no_declared_workspace_fails(tmp_path):
    rows = [_placed("p/control", "control", "a" * 40, tmp_path), _placed("p/other", "other", "a" * 40, tmp_path)]
    gate = gates.gate_same_code(rows, {"control": tmp_path})
    assert not gate.ok and "p/other" in gate.detail, gate


def test_a_declared_root_reached_through_a_symlink_matches(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    rows = [_placed("p/control", "control", "a" * 40, tmp_path / "link")]
    gate = gates.gate_same_code(rows, {"control": real})
    assert gate.ok, gate


def test_a_declared_workspace_with_no_path_fails(tmp_path):
    rows = [_placed("p/control", "control", "a" * 40, tmp_path)]
    for empty in ("", Path("")):
        gate = gates.gate_same_code(rows, {"control": empty})
        assert not gate.ok and "not absolute" in gate.detail and "control" in gate.detail, gate


def test_a_relative_declared_directory_fails(tmp_path):
    rows = [_placed("p/control", "control", "a" * 40, tmp_path)]
    gate = gates.gate_same_code(rows, {"control": "relative/dir"})
    assert not gate.ok and "not absolute" in gate.detail and "control" in gate.detail, gate


def test_a_relative_code_root_fails(tmp_path):
    rows = [_placed("p/control", "control", "a" * 40, "relative/dir")]
    gate = gates.gate_same_code(rows, {"control": tmp_path})
    assert not gate.ok and "not absolute" in gate.detail and "p/control" in gate.detail, gate


def test_a_row_with_no_code_root_fails(tmp_path):
    rows = [{"row_id": "p/control", "arm": "control", "code": {"fingerprint": "a" * 40}}]
    gate = gates.gate_same_code(rows, {"control": tmp_path})
    assert not gate.ok and "p/control" in gate.detail and "no code.root" in gate.detail, gate


POINTS = {"p": {"n_versions": 2, "batch_size": 4}}


def _measured(arm, *, span, concurrency, root, fingerprint="a" * 40, sha="d" * 64, groups=8, versions=2):
    return {
        "point": "p", "arm": arm, "row_id": f"p/{arm}", "span": span, "versions_done": versions,
        "livelocked": False, "consumed_groups": groups, "tokens_per_group": 100.0, "consumed_tokens": 800,
        "mean_concurrency": concurrency, "peak_concurrency": concurrency + 1,
        "code": {"fingerprint": fingerprint, "root": str(root)},
        "rerun": {"script": "workflow/validate/experiments/x.py", "script_sha256": sha, "spec": {}},
    }


def test_judge_gates_a_treatment_against_the_control_at_its_point(tmp_path):
    rows = [
        _measured("control", span=200.0, concurrency=4.0, root=tmp_path),
        _measured("treatment", span=100.0, concurrency=5.0, root=tmp_path),
    ]
    judgement = gates.judge(rows, control="control", points=POINTS)
    assert judgement["ok"], judgement
    assert judgement["summary"]["per_point"] == {"p/treatment": 2.0}, judgement["summary"]
    assert [row["speedup"] for row in judgement["rows"]] == [1.0, 2.0], judgement["rows"]
    assert judgement["gates"]["same_code"]["ok"] and judgement["gates"]["same_driver"]["ok"], judgement["gates"]


def test_judge_reports_a_control_that_did_not_finish(tmp_path):
    rows = [
        _measured("control", span=200.0, concurrency=4.0, root=tmp_path, versions=1),
        _measured("treatment", span=100.0, concurrency=5.0, root=tmp_path),
    ]
    judgement = gates.judge(rows, control="control", points=POINTS)
    assert not judgement["ok"] and "p" in judgement["control_failures"], judgement


def test_judge_is_not_ok_when_the_drivers_differ(tmp_path):
    rows = [
        _measured("control", span=200.0, concurrency=4.0, root=tmp_path),
        _measured("treatment", span=100.0, concurrency=5.0, root=tmp_path, sha="e" * 64),
    ]
    judgement = gates.judge(rows, control="control", points=POINTS)
    assert not judgement["ok"] and not judgement["gates"]["same_driver"]["ok"], judgement["gates"]


def test_judge_passes_the_declared_workspaces_to_g5(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    rows = [
        _measured("control", span=200.0, concurrency=4.0, root=a, fingerprint="a" * 40),
        _measured("treatment", span=100.0, concurrency=5.0, root=b, fingerprint="b" * 40),
    ]
    assert not gates.judge(rows, control="control", points=POINTS)["ok"]
    assert gates.judge(rows, control="control", points=POINTS, arm_roots={"control": a, "treatment": b})["ok"]


def test_judge_refuses_a_point_with_no_control(tmp_path):
    rows = [_measured("treatment", span=100.0, concurrency=5.0, root=tmp_path)]
    with pytest.raises(ValueError, match="control"):
        gates.judge(rows, control="control", points=POINTS)


def test_judge_refuses_a_row_at_a_point_it_was_not_told_about(tmp_path):
    rows = [_measured("control", span=200.0, concurrency=4.0, root=tmp_path)]
    with pytest.raises(ValueError, match="n_versions"):
        gates.judge(rows, control="control", points={})


def test_judge_refuses_two_rows_with_one_row_id(tmp_path):
    rows = [
        _measured("control", span=200.0, concurrency=4.0, root=tmp_path),
        _measured("control", span=210.0, concurrency=4.0, root=tmp_path),
        _measured("treatment", span=100.0, concurrency=5.0, root=tmp_path),
    ]
    with pytest.raises(ValueError, match="p/control"):
        gates.judge(rows, control="control", points=POINTS)


def test_judge_refuses_a_row_without_an_arm(tmp_path):
    broken = _measured("treatment", span=100.0, concurrency=5.0, root=tmp_path)
    del broken["arm"]
    rows = [_measured("control", span=200.0, concurrency=4.0, root=tmp_path), broken]
    with pytest.raises(ValueError, match="arm"):
        gates.judge(rows, control="control", points=POINTS)


def test_judge_refuses_a_row_that_is_not_a_mapping():
    with pytest.raises(ValueError, match="mapping"):
        gates.judge(["control"], control="control", points=POINTS)


def test_summary_document_carries_the_judgement_and_the_declared_workspaces(tmp_path):
    rows = [
        _measured("control", span=200.0, concurrency=4.0, root=tmp_path),
        _measured("treatment", span=100.0, concurrency=5.0, root=tmp_path),
    ]
    judgement = gates.judge(rows, control="control", points=POINTS)
    sides = {"control": {"name": "root", "path": "/r"}, "treatment": {"name": "side-b", "path": "/r/w/side-b"}}
    document = gates.summary_document(judgement, sides)
    assert set(document) == {"rows", "summary", "gates", "workspaces", "ok", "control_failures"}, document
    assert document["workspaces"] == sides and document["rows"] == judgement["rows"], document
    assert document["ok"] == judgement["ok"] and document["control_failures"] == {}, document
    assert "p/treatment" in gates.render(judgement), gates.render(judgement)


def test_workspace_name_inverts_workspace_path():
    for name in ("root", "side-b"):
        assert gates.workspace_name(gates.workspace_path(name)) == name, name


def test_workspace_name_resolves_a_symlinked_path(tmp_path):
    link = tmp_path / "link"
    link.symlink_to(gates.workspace_path("root"))
    assert gates.workspace_name(link) == "root"


def test_workspace_name_refuses_a_directory_that_is_no_workspace(tmp_path):
    with pytest.raises(ValueError, match=str(tmp_path)):
        gates.workspace_name(tmp_path)
    nested = gates.workspace_path("side-b") / "deeper"
    with pytest.raises(ValueError, match="deeper"):
        gates.workspace_name(nested)


def test_sides_of_names_the_workspace_each_arm_ran_in():
    rows = [
        _measured("control", span=200.0, concurrency=4.0, root=gates.workspace_path("root")),
        _measured("treatment", span=100.0, concurrency=5.0, root=gates.workspace_path("side-b")),
    ]
    sides = gates.sides_of(rows)
    assert sides == {
        "control": {"name": "root", "path": str(gates.workspace_path("root"))},
        "treatment": {"name": "side-b", "path": str(gates.workspace_path("side-b"))},
    }, sides


def test_sides_of_refuses_an_arm_that_ran_in_two_directories():
    first = _measured("control", span=200.0, concurrency=4.0, root=gates.workspace_path("root"))
    elsewhere = {**first["code"], "root": str(gates.workspace_path("side-b"))}
    second = {**first, "point": "q", "row_id": "q/control", "code": elsewhere}
    with pytest.raises(ValueError, match="control"):
        gates.sides_of([first, second])


def test_sides_of_refuses_a_row_with_no_code_root():
    row = _measured("control", span=200.0, concurrency=4.0, root=gates.workspace_path("root"))
    row["code"] = {"fingerprint": "a" * 40}
    with pytest.raises(ValueError, match="p/control"):
        gates.sides_of([row])


@pytest.mark.parametrize(
    "field",
    ["span", "versions_done", "consumed_groups", "tokens_per_group", "consumed_tokens", "mean_concurrency",
     "peak_concurrency"],
)
def test_judge_refuses_a_row_missing_a_measured_field(tmp_path, field):
    broken = _measured("treatment", span=100.0, concurrency=5.0, root=tmp_path)
    del broken[field]
    rows = [_measured("control", span=200.0, concurrency=4.0, root=tmp_path), broken]
    with pytest.raises(ValueError, match=field):
        gates.judge(rows, control="control", points=POINTS)


@pytest.mark.parametrize("span", [0.0, -5.0, "100", None, True])
def test_judge_refuses_a_span_that_is_not_a_positive_number(tmp_path, span):
    rows = [
        _measured("control", span=200.0, concurrency=4.0, root=tmp_path),
        _measured("treatment", span=span, concurrency=5.0, root=tmp_path),
    ]
    with pytest.raises(ValueError, match="span"):
        gates.judge(rows, control="control", points=POINTS)


def test_workspace_name_refuses_a_child_that_is_no_valid_workspace_name():
    base = gates.workspace_path("side-b").parent
    for bad in (".runs", "Bad_Name"):
        with pytest.raises(ValueError, match=bad):
            gates.workspace_name(base / bad)
