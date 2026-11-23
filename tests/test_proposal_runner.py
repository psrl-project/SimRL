"""What a round asks of git, the workspace command and pytest, against a throwaway repository."""

from __future__ import annotations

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
