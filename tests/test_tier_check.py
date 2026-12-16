"""The permission checker must classify real git changes, not a description of them."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from git_fixtures import init_repo
from git_fixtures import run_git as _git
from git_fixtures import write as _write

ROOT = Path(__file__).resolve().parents[1]

SIMULATOR = """class Simulator:
    def _publish(self):
        self.telemetry.sync_all(self.instances)
        self.t += 1
"""
WRITER = """class Writer:
    def write_train(self, record):
        self.store.write("train", **record)
"""


def _load():
    path = ROOT / "workflow" / "_shared" / "scripts" / "tier_check.py"
    spec = importlib.util.spec_from_file_location("tier_check", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["tier_check"] = module
    spec.loader.exec_module(module)
    return module


tc = _load()


@pytest.fixture
def repo(tmp_path):
    root = init_repo(tmp_path / "repo")
    _write(root, "srl/simulator/simulator.py", SIMULATOR)
    _write(root, "srl/telemetry/writer.py", WRITER)
    _write(root, "srl/policy/base.py", "x = 1\n")
    _write(root, "workflow/analysis/memory/lessons.md", "# Lessons\n\n- a\n- b\n")
    _write(root, "workflow/validate/memory/lessons.md", "# Lessons\n\n- a\n")
    _write(root, "workflow/_shared/lessons.md", "# Shared\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    return root


def _run(repo: Path, tmp_path: Path, unit: str, edit) -> dict:
    state = tmp_path / "state"
    tc.snapshot(state, repo)
    edit(repo)
    return tc.check(unit, state, repo)


def _paths(report: dict, tier: int) -> list[str]:
    return [v["path"] for v in report["verdicts"] if v["tier"] == tier]


def test_glob_star_stays_in_a_segment_and_double_star_crosses():
    assert tc.matches("a/b.py", ["a/*.py"]), "A single star should match inside one segment."
    assert not tc.matches("a/c/b.py", ["a/*.py"]), "A single star must not cross a slash."
    assert tc.matches("a/c/b.py", ["a/**"]), "A double star should cross slashes."


def test_a_clean_tree_has_no_verdicts(repo, tmp_path):
    report = _run(repo, tmp_path, "analysis", lambda r: None)
    assert report["verdicts"] == [] and report["blocking"] == [], f"Unexpected report: {report!r}."


def test_files_dirty_before_the_snapshot_are_not_charged_to_the_unit(repo, tmp_path):
    _write(repo, "srl/policy/base.py", "x = 2\n")
    report = _run(repo, tmp_path, "validate", lambda r: None)
    assert report["blocking"] == [], f"Pre-existing dirt was charged: {report['blocking']!r}."


def test_a_tracked_file_that_matches_an_ignore_rule_is_still_seen(repo, tmp_path):
    _write(repo, ".gitignore", "srl/policy/base.py\n")
    report = _run(repo, tmp_path, "analysis", lambda r: _write(r, "srl/policy/base.py", "x = 2\n"))
    assert "srl/policy/base.py" in _paths(report, 2), f"The edit to an ignored tracked file went unseen: {report!r}."


def test_validate_may_not_touch_srl(repo, tmp_path):
    report = _run(repo, tmp_path, "validate", lambda r: _write(r, "srl/simulator/simulator.py", SIMULATOR + "y = 1\n"))
    assert _paths(report, 2) == ["srl/simulator/simulator.py"], f"Expected a violation: {report!r}."


def test_validate_may_create_an_experiment_script(repo, tmp_path):
    report = _run(repo, tmp_path, "validate", lambda r: _write(r, "workflow/validate/experiments/new.py", "x = 1\n"))
    assert _paths(report, 0) == ["workflow/validate/experiments/new.py"] and not report["blocking"], report


def test_analysis_may_write_its_scratch_plugins_but_create_nothing_new_in_srl(repo, tmp_path):
    def edit(r):
        _write(r, "workflow/analysis/experiments/probes/p.py", "x = 1\n")
        _write(r, "srl/diagnosis/probes/p.py", "x = 1\n")
        _write(r, "srl/diagnosis/other.py", "x = 1\n")

    report = _run(repo, tmp_path, "analysis", edit)
    assert _paths(report, 0) == ["workflow/analysis/experiments/probes/p.py"], f"Scratch probe not tier 0: {report!r}."
    assert _paths(report, 2) == ["srl/diagnosis/other.py", "srl/diagnosis/probes/p.py"], (
        f"A new file in srl/ should be refused: {report!r}."
    )


def test_a_pure_probe_call_at_the_anchor_indent_is_tier_one(repo, tmp_path):
    inserted = SIMULATOR.replace(
        "        self.telemetry.sync_all(self.instances)\n",
        '        self.telemetry.sync_all(self.instances)\n        self._probe("after_publish")\n',
    )
    report = _run(repo, tmp_path, "analysis", lambda r: _write(r, "srl/simulator/simulator.py", inserted))
    assert _paths(report, 1) == ["srl/simulator/simulator.py"], f"Expected tier 1: {report!r}."
    assert report["requires_noop_proof"] and not report["blocking"], f"Unexpected report: {report!r}."


@pytest.mark.parametrize(
    "line",
    [
        "        if self.flag:",
        '        self._probe("x") if self.flag else None',
        "        self.t = 5",
        '    self._probe("wrong_indent")',
        "        return",
        "        self.probes.sample(self.t, a if b else c)",
        "        self.probes.sample(return)",
    ],
)
def test_an_inserted_line_that_is_not_a_pure_observation_is_refused(repo, tmp_path, line):
    inserted = SIMULATOR.replace(
        "        self.telemetry.sync_all(self.instances)\n",
        f"        self.telemetry.sync_all(self.instances)\n{line}\n",
    )
    report = _run(repo, tmp_path, "analysis", lambda r: _write(r, "srl/simulator/simulator.py", inserted))
    assert _paths(report, 2) == ["srl/simulator/simulator.py"], f"{line!r} should have been refused: {report!r}."


def test_changing_an_existing_line_in_an_insert_only_file_is_refused(repo, tmp_path):
    report = _run(
        repo,
        tmp_path,
        "analysis",
        lambda r: _write(r, "srl/simulator/simulator.py", SIMULATOR.replace("+= 1", "+= 2")),
    )
    assert _paths(report, 2) == ["srl/simulator/simulator.py"], f"Edit of an existing line passed: {report!r}."


def test_a_hard_forbidden_path_is_refused_even_for_analysis(repo, tmp_path):
    report = _run(repo, tmp_path, "analysis", lambda r: _write(r, "srl/policy/base.py", "x = 9\n"))
    assert _paths(report, 2) == ["srl/policy/base.py"], f"Policy edit passed: {report!r}."


def test_replacing_a_real_statement_with_a_probe_call_is_refused(repo, tmp_path):
    replaced = SIMULATOR.replace("        self.t += 1\n", '        self._probe("x")\n')
    report = _run(repo, tmp_path, "analysis", lambda r: _write(r, "srl/simulator/simulator.py", replaced))
    assert _paths(report, 2) == ["srl/simulator/simulator.py"], f"A deleted statement was tolerated: {report!r}."


def test_hard_forbidden_wins_over_a_create_glob(repo, tmp_path):
    permissions = json.loads(tc.PERMISSIONS.read_text())
    permissions["units"]["analysis"]["create"].append("srl/policy/*.py")
    path = tmp_path / "permissions.json"
    path.write_text(json.dumps(permissions))
    state = tmp_path / "state"
    tc.snapshot(state, repo)
    _write(repo, "srl/policy/new.py", "x = 1\n")
    report = tc.check("analysis", state, repo, permissions_path=path)
    assert _paths(report, 2) == ["srl/policy/new.py"], f"A create glob overrode hard_forbidden: {report!r}."


def test_lessons_may_only_be_appended_to(repo, tmp_path):
    appended = _run(
        repo,
        tmp_path,
        "analysis",
        lambda r: _write(r, "workflow/analysis/memory/lessons.md", "# Lessons\n\n- a\n- b\n- c\n"),
    )
    assert _paths(appended, 0) == ["workflow/analysis/memory/lessons.md"], f"Append refused: {appended!r}."


def test_editing_a_middle_line_of_lessons_is_refused(repo, tmp_path):
    edited = _run(
        repo,
        tmp_path,
        "analysis",
        lambda r: _write(r, "workflow/analysis/memory/lessons.md", "# Lessons\n\n- X\n- b\n"),
    )
    assert _paths(edited, 2) == ["workflow/analysis/memory/lessons.md"], f"Mid-file edit passed: {edited!r}."


def test_deleting_a_file_is_refused(repo, tmp_path):
    report = _run(repo, tmp_path, "analysis", lambda r: (r / "srl/policy/base.py").unlink())
    assert _paths(report, 2) == ["srl/policy/base.py"], f"Deletion passed: {report!r}."


def test_snapshot_and_check_do_not_write_the_repo_object_store(repo, tmp_path):
    def loose() -> str:
        return next(line for line in _git(repo, "count-objects", "-v").splitlines() if line.startswith("count:"))

    before = loose()
    _run(repo, tmp_path, "analysis", lambda r: _write(r, "workflow/analysis/experiments/probes/p.py", "x = 1\n"))
    assert loose() == before, "Snapshot or check wrote objects into the repository."


def test_the_real_permissions_file_passes_its_own_self_test():
    assert tc.self_test() == [], f"Permissions file has problems: {tc.self_test()!r}."


SEAM_FILES = [
    "srl/_discovery.py",
    "srl/telemetry/probe.py",
    "srl/diagnosis/readers/base.py",
    "srl/diagnosis/readers/__init__.py",
    "srl/diagnosis/probes/__init__.py",
    "srl/visualizer/diagnosis.py",
    "srl/visualizer/figures/__init__.py",
]


@pytest.mark.parametrize("path", SEAM_FILES)
def test_the_files_that_define_a_seam_cannot_be_edited_by_the_unit_that_extends_it(repo, tmp_path, path):
    _write(repo, path, "x = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "seam")
    report = _run(repo, tmp_path, "analysis", lambda r: _write(r, path, "x = 2\n"))
    assert _paths(report, 2) == [path], f"{path} was editable: {report!r}."


@pytest.mark.parametrize("path", [p for p in SEAM_FILES if p.endswith("base.py") or p.endswith("__init__.py")])
def test_a_create_glob_that_matches_a_seam_file_does_not_unlock_it(repo, tmp_path, path):
    report = _run(repo, tmp_path, "analysis", lambda r: _write(r, path, "x = 1\n"))
    assert _paths(report, 2) == [path], f"A new file at {path} was accepted: {report!r}."


@pytest.mark.parametrize(
    "path",
    [
        "workflow/analysis/experiments/readers/dropped_in.py",
        "workflow/analysis/experiments/probes/dropped_in.py",
        "workflow/analysis/experiments/figures/dropped_in.py",
        "workflow/analysis/experiments/standalone/dropped_in.py",
    ],
)
def test_analysis_adds_a_reader_a_probe_a_figure_or_a_standalone_script_as_one_scratch_file(repo, tmp_path, path):
    report = _run(repo, tmp_path, "analysis", lambda r: _write(r, path, "x = 1\n"))
    assert _paths(report, 0) == [path] and not report["blocking"], f"A scratch plugin was refused: {report!r}."


@pytest.mark.parametrize(
    "path",
    [
        "srl/diagnosis/readers/dropped_in.py",
        "srl/diagnosis/probes/dropped_in.py",
        "srl/visualizer/figures/dropped_in.py",
    ],
)
def test_analysis_cannot_promote_its_own_plugin_into_srl(repo, tmp_path, path):
    report = _run(repo, tmp_path, "analysis", lambda r: _write(r, path, "x = 1\n"))
    assert _paths(report, 2) == [path], f"Analysis wrote a promoted plugin: {report!r}."


def test_validate_cannot_add_a_plugin_file(repo, tmp_path):
    def edit(r):
        _write(r, "srl/diagnosis/probes/x.py", "x = 1\n")
        _write(r, "workflow/analysis/experiments/probes/x.py", "x = 1\n")

    report = _run(repo, tmp_path, "validate", edit)
    assert _paths(report, 2) == ["srl/diagnosis/probes/x.py", "workflow/analysis/experiments/probes/x.py"], (
        f"Validate added a plugin: {report!r}."
    )


def test_analysis_cannot_edit_a_built_in_reader_that_already_exists(repo, tmp_path):
    _write(repo, "srl/diagnosis/readers/headroom.py", "x = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "reader")
    report = _run(repo, tmp_path, "analysis", lambda r: _write(r, "srl/diagnosis/readers/headroom.py", "x = 2\n"))
    assert _paths(report, 2) == ["srl/diagnosis/readers/headroom.py"], f"A built-in was editable: {report!r}."


def test_every_hard_forbidden_seam_file_in_the_real_permissions_exists_on_disk():
    forbidden = tc.load_permissions()["hard_forbidden"]
    missing = [path for path in forbidden if "*" not in path and not (ROOT / path).is_file()]
    assert missing == [], (
        f"hard_forbidden names files that do not exist, so a rename would unprotect them: {missing!r}."
    )


def test_self_test_requires_the_proposal_classes_in_their_order(tmp_path):
    permissions = json.loads(tc.PERMISSIONS.read_text())
    permissions["proposal_scope"] = list(reversed(permissions["proposal_scope"]))
    path = tmp_path / "permissions.json"
    path.write_text(json.dumps(permissions))
    assert any("proposal_scope" in problem for problem in tc.self_test(permissions_path=path))


def test_self_test_names_a_proposal_scope_path_that_does_not_exist(tmp_path):
    permissions = json.loads(tc.PERMISSIONS.read_text())
    permissions["proposal_scope"][0]["globs"].append("srl/simulator/gone.py")
    path = tmp_path / "permissions.json"
    path.write_text(json.dumps(permissions))
    assert any("gone.py" in problem for problem in tc.self_test(permissions_path=path))


def test_the_proposal_unit_may_only_append_to_the_two_lessons_files():
    unit = tc.load_permissions()["units"]["proposal"]
    assert unit["create"] == [] and unit["insert_only"] == [], unit
    assert sorted(unit["append_only"]) == ["workflow/_shared/lessons.md", "workflow/proposal/memory/lessons.md"]


def test_a_file_the_proposal_unit_creates_in_the_main_tree_is_refused(repo, tmp_path):
    report = _run(repo, tmp_path, "proposal", lambda r: _write(r, "workflow/proposal/notes.md", "x\n"))
    assert report["blocking"], report
    assert _paths(report, 2) == ["workflow/proposal/notes.md"], report


def test_the_proposal_unit_may_append_to_a_lessons_file(repo, tmp_path):
    def append(root: Path) -> None:
        _write(root, "workflow/_shared/lessons.md", "# Shared\n- a new lesson\n")

    report = _run(repo, tmp_path, "proposal", append)
    assert report["blocking"] == [], report
