"""Make every test import the `srl` of the checkout it lives in, and hold the fixtures the workspace tests share."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from git_fixtures import git, init_repo, write

ROOT = Path(__file__).resolve().parents[1]


def pytest_configure(config):
    import srl

    # Hand-built rows and manifests in tests carry a commit. A run under pin keeps its real one.
    os.environ.setdefault("SIMRL_CODE_COMMIT", "test-commit")
    imported = Path(srl.__file__).resolve()
    if not imported.is_relative_to(ROOT):
        raise pytest.UsageError(
            f"The tests import srl from {imported}, not from {ROOT}. "
            "The environment's editable install maps srl to one fixed directory. "
            "Run python -m pytest from the checkout root, or set pythonpath in pyproject.toml."
        )


@pytest.fixture(autouse=True)
def unpinned_tree(monkeypatch):
    """Run every test as if `pin` had pinned no tree, because replay and zoom then read drivers from `root`."""
    monkeypatch.delenv("SIMRL_CODE_ROOT", raising=False)


# The fixtures below import `workspace_fixtures` when a test asks for them, not when conftest loads, because that
# module puts the workflow scripts on `sys.path` and imports them, which the tests that never ask for these fixtures
# must not pay for or see.


@pytest.fixture
def repo(tmp_path):
    from workspace_fixtures import GITIGNORE

    root = init_repo(tmp_path / "repo")
    write(root, ".gitignore", GITIGNORE)
    write(root, "srl/__init__.py", 'WHO = "head"\n')
    write(root, "workflow/validate/experiments/smoke.py", "x = 1\n")
    write(root, "third_party/pins.json", "{}\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")
    return root


@pytest.fixture
def old_commit(tmp_path):
    """
    A repository and a commit of it that predates the ignore rules for what `carry` and `link_shared` place.

    The main checkout has the full rules and holds the scripts and the data, as the real one does.
    """
    from workspace_fixtures import OLD_GITIGNORE, _old_commit

    return _old_commit(init_repo(tmp_path / "repo"), OLD_GITIGNORE)


@pytest.fixture
def bare_old_commit(tmp_path):
    """
    Like `old_commit`, but the commit predates every ignore rule, the ones for the experiment drivers included.

    A driver written into a workspace of that commit therefore shows in `git status` as untracked.
    """
    from workspace_fixtures import BARE_GITIGNORE, _old_commit

    return _old_commit(init_repo(tmp_path / "repo"), BARE_GITIGNORE)
