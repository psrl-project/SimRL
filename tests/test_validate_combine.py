"""`gates.py combine`: gating the rows of a comparison whose sides ran in different workspaces."""

from __future__ import annotations

import importlib.util
import json
import subprocess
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
POINTS = {"p": {"n_versions": 2, "batch_size": 4}}


def _row(arm, *, span, concurrency, root, fingerprint, sha="d" * 64, point="p", versions=2):
    return {
        "point": point, "arm": arm, "row_id": f"{point}/{arm}", "span": span, "versions_done": versions,
        "livelocked": False, "consumed_groups": 8, "tokens_per_group": 100.0, "consumed_tokens": 800,
        "mean_concurrency": concurrency, "peak_concurrency": concurrency + 1,
        "code": {"fingerprint": fingerprint, "root": str(root)},
        "rerun": {"script": "workflow/validate/experiments/x.py", "script_sha256": sha, "spec": {}},
    }


def _sides(tmp_path, *, control_root, treatment_root, points_b=POINTS):
    a, b = tmp_path / "control.json", tmp_path / "treatment.json"
    a.write_text(json.dumps({"rows": [_row("control", span=200.0, concurrency=4.0, root=control_root,
                                           fingerprint="a" * 40)], "points": POINTS}))
    b.write_text(json.dumps({"rows": [_row("treatment", span=100.0, concurrency=5.0, root=treatment_root,
                                           fingerprint="b" * 40)], "points": points_b}))
    return a, b


def test_root_names_the_main_checkout():
    common = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"], text=True
    ).strip()
    assert gates.workspace_path("root").resolve() == Path(common).parent.resolve()


def test_a_dev_name_is_under_the_workspaces_directory():
    path = gates.workspace_path("side-b")
    assert path.parent == gates.workspace_path("root") / "workflow" / "_shared" / "workspaces", path
    assert path.name == "side-b", path


def test_an_invalid_name_is_refused():
    with pytest.raises(ValueError, match="Bad_Name"):
        gates.workspace_path("Bad_Name")


def test_two_declared_workspaces_combine_into_one_gated_summary(tmp_path):
    a, b = _sides(tmp_path, control_root=gates.workspace_path("root"), treatment_root=gates.workspace_path("side-b"))
    out = tmp_path / "summary.json"
    code = gates.main(["combine", str(a), str(b), "--control", "control",
                       "--workspace", "control=root", "--workspace", "treatment=side-b", "--out", str(out)])
    assert code == 0
    document = json.loads(out.read_text())
    assert document["gates"]["same_code"]["ok"], document["gates"]
    assert document["workspaces"]["treatment"]["name"] == "side-b", document["workspaces"]
    assert document["summary"]["per_point"] == {"p/treatment": 2.0}, document["summary"]


def test_undeclared_sides_on_two_fingerprints_fail_g5(tmp_path):
    root = gates.workspace_path("root")
    a, b = _sides(tmp_path, control_root=root, treatment_root=root)
    out = tmp_path / "summary.json"
    assert gates.main(["combine", str(a), str(b), "--control", "control", "--out", str(out)]) == 1
    assert not json.loads(out.read_text())["gates"]["same_code"]["ok"]


def test_undeclared_sides_write_the_workspaces_their_rows_ran_in(tmp_path):
    a, b = _sides(tmp_path, control_root=gates.workspace_path("root"), treatment_root=gates.workspace_path("side-b"))
    out = tmp_path / "summary.json"
    assert gates.main(["combine", str(a), str(b), "--control", "control", "--out", str(out)]) == 1
    assert json.loads(out.read_text())["workspaces"] == {
        "control": {"name": "root", "path": str(gates.workspace_path("root"))},
        "treatment": {"name": "side-b", "path": str(gates.workspace_path("side-b"))},
    }


def test_the_summary_holds_ok_and_the_control_failures(tmp_path):
    a, b = _sides(tmp_path, control_root=gates.workspace_path("root"), treatment_root=gates.workspace_path("side-b"))
    out = tmp_path / "summary.json"
    gates.main(["combine", str(a), str(b), "--control", "control",
                "--workspace", "control=root", "--workspace", "treatment=side-b", "--out", str(out)])
    document = json.loads(out.read_text())
    assert document["ok"] is True and document["control_failures"] == {}, document
    assert set(document) == {"rows", "summary", "gates", "workspaces", "ok", "control_failures"}, set(document)


def test_a_control_that_did_not_finish_still_writes_a_summary_and_exits_1(tmp_path):
    a, b = tmp_path / "control.json", tmp_path / "treatment.json"
    root, other = gates.workspace_path("root"), gates.workspace_path("side-b")
    a.write_text(json.dumps({"rows": [_row("control", span=200.0, concurrency=4.0, root=root, fingerprint="a" * 40,
                                           versions=1)], "points": POINTS}))
    b.write_text(json.dumps({"rows": [_row("treatment", span=100.0, concurrency=5.0, root=other,
                                           fingerprint="b" * 40)], "points": POINTS}))
    out = tmp_path / "summary.json"
    code = gates.main(["combine", str(a), str(b), "--control", "control", "--out", str(out)])
    document = json.loads(out.read_text())
    assert code == 1 and document["ok"] is False, document
    assert "p" in document["control_failures"], document["control_failures"]


def test_a_stale_summary_is_removed_when_the_inputs_are_invalid(tmp_path):
    out = tmp_path / "summary.json"
    out.write_text("{}")
    code = gates.main(["combine", str(tmp_path / "absent.json"), "--control", "control", "--out", str(out)])
    assert code == 2 and not out.exists(), "An older summary survived an invalid run."


def test_a_duplicate_declaration_is_an_input_error(tmp_path):
    a, b = _sides(tmp_path, control_root=tmp_path, treatment_root=tmp_path)
    code = gates.main(["combine", str(a), str(b), "--control", "control", "--workspace", "control=root",
                       "--workspace", "control=side-b", "--workspace", "treatment=root",
                       "--out", str(tmp_path / "summary.json")])
    assert code == 2


def test_a_declared_arm_with_no_rows_is_an_input_error(tmp_path, capsys):
    a, b = _sides(tmp_path, control_root=tmp_path, treatment_root=tmp_path)
    code = gates.main(["combine", str(a), str(b), "--control", "control", "--workspace", "control=root",
                       "--workspace", "treatment=side-b", "--workspace", "ghost=side-c",
                       "--out", str(tmp_path / "summary.json")])
    assert code == 2 and "ghost" in capsys.readouterr().err


def test_swapped_declarations_fail_g5(tmp_path):
    a, b = _sides(tmp_path, control_root=gates.workspace_path("root"), treatment_root=gates.workspace_path("side-b"))
    out = tmp_path / "summary.json"
    code = gates.main(["combine", str(a), str(b), "--control", "control",
                       "--workspace", "control=side-b", "--workspace", "treatment=root", "--out", str(out)])
    assert code == 1
    assert "outside" in json.loads(out.read_text())["gates"]["same_code"]["detail"]


def test_sides_that_disagree_on_the_points_are_refused(tmp_path):
    a, b = _sides(tmp_path, control_root=tmp_path, treatment_root=tmp_path,
                  points_b={"p": {"n_versions": 3, "batch_size": 4}})
    with pytest.raises(ValueError, match="'p'"):
        gates.load_sides([a, b])


def test_one_arm_in_two_files_at_two_points_combines(tmp_path):
    points = {**POINTS, "q": {"n_versions": 2, "batch_size": 4}}
    a, b = tmp_path / "at_p.json", tmp_path / "at_q.json"
    a.write_text(json.dumps({"rows": [_row("control", span=200.0, concurrency=4.0, root=tmp_path,
                                           fingerprint="a" * 40)], "points": POINTS}))
    b.write_text(json.dumps({"rows": [_row("control", span=300.0, concurrency=4.0, root=tmp_path,
                                           fingerprint="a" * 40, point="q")], "points": {"q": points["q"]}}))
    rows, merged = gates.load_sides([a, b])
    assert [row["row_id"] for row in rows] == ["p/control", "q/control"], rows
    assert merged == points, merged


def test_a_row_id_in_two_files_is_refused(tmp_path):
    a, _ = _sides(tmp_path, control_root=tmp_path, treatment_root=tmp_path)
    with pytest.raises(ValueError, match="p/control"):
        gates.load_sides([a, a])


def test_a_row_without_an_arm_is_an_input_error(tmp_path, capsys):
    a, b = _sides(tmp_path, control_root=tmp_path, treatment_root=tmp_path)
    document = json.loads(b.read_text())
    del document["rows"][0]["arm"]
    b.write_text(json.dumps(document))
    code = gates.main(["combine", str(a), str(b), "--control", "control", "--out", str(tmp_path / "summary.json")])
    assert code == 2 and "arm" in capsys.readouterr().err


def test_two_control_rows_at_one_point_are_an_input_error(tmp_path):
    a, _ = _sides(tmp_path, control_root=tmp_path, treatment_root=tmp_path)
    document = json.loads(a.read_text())
    document["rows"].append(dict(document["rows"][0]))
    a.write_text(json.dumps(document))
    code = gates.main(["combine", str(a), "--control", "control", "--out", str(tmp_path / "summary.json")])
    assert code == 2


def test_a_rows_file_that_is_not_a_document_is_an_input_error(tmp_path, capsys):
    broken = tmp_path / "list.json"
    broken.write_text(json.dumps([1, 2]))
    code = gates.main(["combine", str(broken), "--control", "control", "--out", str(tmp_path / "summary.json")])
    assert code == 2 and "list.json" in capsys.readouterr().err
    broken.write_text(json.dumps({"rows": {}, "points": {}}))
    assert gates.main(["combine", str(broken), "--control", "control", "--out", str(tmp_path / "s.json")]) == 2


def test_a_malformed_declaration_is_a_usage_error(tmp_path):
    a, b = _sides(tmp_path, control_root=tmp_path, treatment_root=tmp_path)
    code = gates.main(["combine", str(a), str(b), "--control", "control", "--workspace", "control",
                       "--out", str(tmp_path / "summary.json")])
    assert code == 2


def test_combine_imports_no_srl(tmp_path):
    a, b = _sides(tmp_path, control_root=tmp_path, treatment_root=tmp_path)
    probe = (
        "import runpy, sys\n"
        f"sys.argv = ['gates.py', 'combine', {str(a)!r}, {str(b)!r}, '--control', 'control', "
        "'--workspace', 'control=root', '--workspace', 'treatment=side-b', "
        f"'--out', {str(tmp_path / 's.json')!r}]\n"
        "try:\n"
        f"    runpy.run_path({str(ROOT / 'workflow/validate/scripts/gates.py')!r}, run_name='__main__')\n"
        "except SystemExit:\n"
        "    pass\n"
        "assert 'srl' not in sys.modules, 'combine imported srl.'\n"
    )
    subprocess.run([sys.executable, "-c", probe], check=True, cwd=tmp_path)


def test_a_missing_rows_file_is_a_usage_error(tmp_path, capsys):
    code = gates.main(["combine", str(tmp_path / "absent.json"), "--control", "control",
                       "--out", str(tmp_path / "summary.json")])
    assert code == 2
    assert "gates combine:" in capsys.readouterr().err


def test_a_rows_file_without_points_is_a_usage_error(tmp_path, capsys):
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({"rows": []}))
    code = gates.main(["combine", str(broken), "--control", "control", "--out", str(tmp_path / "summary.json")])
    assert code == 2
    assert "broken.json" in capsys.readouterr().err


def test_out_naming_a_rows_file_is_refused_and_the_file_survives(tmp_path, capsys):
    a, b = _sides(tmp_path, control_root=tmp_path, treatment_root=tmp_path)
    before = a.read_text()
    code = gates.main(["combine", str(a), str(b), "--control", "control", "--out", str(a)])
    assert code == 2 and a.read_text() == before, "combine removed or rewrote one of its own inputs."
    assert str(a) in capsys.readouterr().err


def test_out_naming_a_rows_file_through_a_symlink_is_refused(tmp_path):
    a, b = _sides(tmp_path, control_root=gates.workspace_path("root"), treatment_root=gates.workspace_path("side-b"))
    link = tmp_path / "link.json"
    link.symlink_to(a)
    assert gates.main(["combine", str(a), str(b), "--control", "control", "--out", str(link)]) == 2
    assert a.exists()


def test_an_arm_with_no_declaration_is_an_input_error_once_any_is_given(tmp_path, capsys):
    a, b = _sides(tmp_path, control_root=tmp_path, treatment_root=tmp_path)
    out = tmp_path / "summary.json"
    code = gates.main(["combine", str(a), str(b), "--control", "control", "--workspace", "control=root",
                       "--out", str(out)])
    assert code == 2 and not out.exists(), "A partial declaration still wrote a summary."
    assert "treatment" in capsys.readouterr().err


def test_a_row_missing_a_measured_field_is_an_input_error(tmp_path, capsys):
    a, b = _sides(tmp_path, control_root=tmp_path, treatment_root=tmp_path)
    document = json.loads(b.read_text())
    del document["rows"][0]["span"]
    b.write_text(json.dumps(document))
    code = gates.main(["combine", str(a), str(b), "--control", "control", "--out", str(tmp_path / "summary.json")])
    assert code == 2 and "span" in capsys.readouterr().err
