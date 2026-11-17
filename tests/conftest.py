"""Make every test import the `srl` of the checkout it lives in."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def pytest_configure(config):
    import srl

    # Hand-built rows and manifests in tests carry a commit. A run under codepin keeps its real one.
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
    """Run every test as if `codepin` had pinned no tree, because replay and zoom then read drivers from `root`."""
    monkeypatch.delenv("SIMRL_CODE_ROOT", raising=False)
