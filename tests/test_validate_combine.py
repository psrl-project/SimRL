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


def _row(arm, *, span, concurrency, root, fingerprint, sha="d" * 64):
    return {
        "point": "p", "arm": arm, "row_id": f"p/{arm}", "span": span, "versions_done": 2, "livelocked": False,
        "consumed_groups": 8, "tokens_per_group": 100.0, "consumed_tokens": 800,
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
    a, b = _sides(tmp_path, control_root=tmp_path, treatment_root=tmp_path)
    out = tmp_path / "summary.json"
    assert gates.main(["combine", str(a), str(b), "--control", "control", "--out", str(out)]) == 1
    assert not json.loads(out.read_text())["gates"]["same_code"]["ok"]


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
    with pytest.raises(ValueError, match="points"):
        gates.load_sides([a, b])


def test_one_arm_in_two_files_is_refused(tmp_path):
    a, _ = _sides(tmp_path, control_root=tmp_path, treatment_root=tmp_path)
    with pytest.raises(ValueError, match="control"):
        gates.load_sides([a, a])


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
