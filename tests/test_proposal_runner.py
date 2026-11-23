"""What a round asks of git, the workspace command and pytest, against a throwaway repository."""

from __future__ import annotations

import subprocess

import pytest
from proposal_fixtures import commit_file, make_repo, new_workspace

from proposal import runner, suite


@pytest.fixture
def repo(tmp_path):
    return make_repo(tmp_path)


def test_main_checkout_and_dev_rows(repo):
    tree = new_workspace(repo, "ws-a")
    assert runner.main_checkout(repo).resolve() == repo.resolve()
    row = runner.dev_row(repo, "ws-a")
    assert row["status"] == "active" and row["parent"] == "root"
    assert runner.main_checkout(tree).resolve() == repo.resolve()
    with pytest.raises(runner.WorkspaceProblem):
        runner.dev_row(repo, "ws-z")


def test_changed_paths_and_ancestry(repo):
    tree = new_workspace(repo, "ws-a")
    base = runner.git(tree, "rev-parse", "HEAD")
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert runner.changed_paths(tree, base) == ["srl/policy/router.py"]
    assert runner.is_ancestor(tree, base, "HEAD") and not runner.is_ancestor(tree, "HEAD", base)


def test_failing_lists_failed_and_erroring_tests(repo):
    tree = new_workspace(repo, "ws-a")
    assert suite.failing(repo, "ws-a", ["tests"]) == set()
    commit_file(tree, "tests/test_bad.py", "def test_bad():\n    assert False\n")
    commit_file(tree, "tests/test_broken.py", "import does_not_exist\n")
    found = suite.failing(repo, "ws-a", ["tests"])
    assert "tests/test_bad.py::test_bad" in found and "tests/test_broken.py" in found, found


def test_new_failures_are_those_not_failing_at_open(repo):
    tree = new_workspace(repo, "ws-a")
    commit_file(tree, "tests/test_old.py", "def test_old():\n    assert False\n")
    baseline = suite.failing(repo, "ws-a", ["tests"])
    commit_file(tree, "tests/test_new.py", "def test_new():\n    assert False\n")
    assert suite.new_failures(repo, "ws-a", ["tests"], baseline) == ["tests/test_new.py::test_new"]


def test_a_run_that_collects_nothing_is_an_error(repo):
    new_workspace(repo, "ws-a")
    with pytest.raises(suite.SuiteError):
        suite.failing(repo, "ws-a", ["tests", "-k", "nothing_matches_this_name"])


def test_a_run_during_which_the_code_changed_is_an_error_naming_that_cause(repo):
    tree = new_workspace(repo, "ws-a")
    mutating = "def test_mutates():\n    open('srl/touched.py', 'w').write('x = 1\\n')\n"
    commit_file(tree, "tests/test_mutates.py", mutating)
    with pytest.raises(suite.SuiteError, match="changed while its tests ran"):
        suite.failing(repo, "ws-a", ["tests"])


def test_a_run_leaves_no_pytest_cache_and_a_clean_status(repo):
    tree = new_workspace(repo, "ws-a")
    assert suite.failing(repo, "ws-a", ["tests"]) == set()
    assert runner.git(tree, "status", "--porcelain") == ""
    assert not (tree / ".pytest_cache").exists()


def test_a_refusal_of_the_workspace_command_is_an_error_not_an_empty_set(repo):
    with pytest.raises(suite.SuiteError, match="without a pytest summary"):
        suite.failing(repo, "ws-unknown", ["tests"])


def test_exit_one_with_a_summary_but_no_readable_id_is_an_error(repo, monkeypatch):
    done = subprocess.CompletedProcess([], 1, stdout="1 failed, 2 passed in 0.12s\n", stderr="")
    monkeypatch.setattr(runner, "workspace", lambda *args, **kwargs: done)
    with pytest.raises(suite.SuiteError, match="no failing test id"):
        suite.failing(repo, "ws-a", ["tests"])


def test_ids_with_spaces_are_read_whole_and_confirmed(repo):
    tree = new_workspace(repo, "ws-a")
    spaced = (
        "import pytest\n\n\n@pytest.mark.parametrize('x', ['a b', 'a c'])\n"
        "def test_spaced(x):\n    assert x == 0\n"
    )
    commit_file(tree, "tests/test_spaced.py", spaced)
    ids = {"tests/test_spaced.py::test_spaced[a b]", "tests/test_spaced.py::test_spaced[a c]"}
    assert suite.failing(repo, "ws-a", ["tests"]) == ids
    assert suite.new_failures(repo, "ws-a", ["tests"], []) == sorted(ids)


def test_a_test_that_fails_once_and_then_passes_is_not_a_new_failure(repo):
    tree = new_workspace(repo, "ws-a")
    flaky = (
        "from pathlib import Path\n\n\ndef test_flaky():\n"
        "    marker = Path(__file__).parents[1] / 'outputs' / 'flaky_marker'\n"
        "    seen = marker.exists()\n"
        "    marker.parent.mkdir(exist_ok=True)\n"
        "    marker.touch()\n"
        "    assert seen\n"
    )
    commit_file(tree, "tests/test_flaky.py", flaky)
    assert suite.new_failures(repo, "ws-a", ["tests"], []) == []


def test_main_checkout_of_a_directory_in_no_repository_is_a_workspace_problem(tmp_path):
    with pytest.raises(runner.WorkspaceProblem):
        runner.main_checkout(tmp_path)


def test_the_registry_record_agrees_with_the_listing_row(repo):
    new_workspace(repo, "ws-a")
    record, row = runner.registered(repo, "ws-a"), runner.dev_row(repo, "ws-a")
    assert record == {key: row[key] for key in ("name", "path", "parent", "status")}
    with pytest.raises(runner.NotRegistered):
        runner.registered(repo, "ws-z")


def test_a_listing_that_is_not_json_is_a_workspace_problem(repo, monkeypatch):
    done = subprocess.CompletedProcess([], 0, stdout="not json", stderr="")
    monkeypatch.setattr(runner, "workspace", lambda *args, **kwargs: done)
    with pytest.raises(runner.WorkspaceProblem):
        runner.dev_row(repo, "ws-a")


def test_the_fingerprint_is_the_one_workspace_run_records(tmp_path):
    root = make_repo(tmp_path)
    tree = new_workspace(root, "ws-a")
    from workspace import identity

    assert runner.fingerprint(tree) == identity.fingerprint(tree)
    before = runner.fingerprint(tree)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert runner.fingerprint(tree) != before


def test_the_suite_exit_code_for_changed_code_is_the_one_workspace_run_gives():
    from workspace import run

    assert suite.CODE_CHANGED == run.EXIT_CHANGED
