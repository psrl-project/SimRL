"""Make every test import the `srl` of the checkout it lives in, and hold the fixtures the workspace tests share."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import types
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


ANALYSIS_PREPARE = ROOT / "workflow" / "analysis" / "scripts" / "prepare.py"

_PREPARE_SIDE_MODULE_CACHE: dict[str, object] = {}


def _load_prepare_script_module(path: Path):
    """Load a `workflow/analysis/scripts/*.py` module by path, cached so a repeated call reuses it."""
    key = str(path)
    if key not in _PREPARE_SIDE_MODULE_CACHE:
        spec = importlib.util.spec_from_file_location(f"prepare_subprocess_shim_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _PREPARE_SIDE_MODULE_CACHE[key] = module
    return _PREPARE_SIDE_MODULE_CACHE[key]


def _run_prepare_side_at_root(module, rest: list[str], root: Path) -> int:
    """
    Replicate `prepare_side.main`, but build at `root` instead of its own hardcoded checkout root.

    `prepare_side.py`'s own CLI has no `--root` flag: in production a row is always replayed
    against the commit it is pinned to, found through the environment `pin.launch` sets, never
    through an argument. A test that fabricates a row under `tmp_path` instead calls `build_side`
    directly with a custom `root`; this does the same on the row-based side's behalf so that a
    full `prepare()` call started from a custom `root` reaches it.
    """
    parser = module._build_parser()
    args = parser.parse_args(rest)
    if not (args.row or args.script or args.output):
        parser.error("A side needs at least one of --row, --script and --output.")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "side.json").write_text(json.dumps(module.build_side(args, root=root)))
    return 0


def _fake_prepare_subprocess_run(argv, *, cwd=None, check=False, **kwargs):
    """
    Run the command `prepare.py` wraps in `workspace.py run ... --` in this process instead.

    `prepare.py` pins each side in a real subprocess so it can run on that side's own commit.
    Paying for a real git-pinned subprocess on every test that calls `prepare()` would be slow,
    and a hand-built row in this suite carries `SIMRL_CODE_COMMIT`'s sentinel value, which real
    git cannot resolve to a commit at all. This runs `prepare_side.py`'s or `diff_briefs.py`'s own
    build directly instead, against the real `srl` this test process already imports, so
    `prepare.py`'s own orchestration (which facets become which flags, where each side's `--out`
    points, how the results are assembled into `session.json`) is exercised against a real build.
    """
    root = Path(argv[argv.index("--root") + 1]) if "--root" in argv else ROOT
    cut = argv.index("--")
    command = argv[cut + 1 :]
    script_path = Path(command[1])
    module = _load_prepare_script_module(script_path)
    rest = list(command[2:])
    if script_path.name == "prepare_side.py":
        returncode = _run_prepare_side_at_root(module, rest, root)
    else:
        returncode = module.main(rest) or 0
    if check and returncode:
        raise subprocess.CalledProcessError(returncode, argv)
    return subprocess.CompletedProcess(argv, returncode)


@pytest.fixture(autouse=True)
def _prepare_sides_in_process(monkeypatch):
    """Redirect every loaded copy of `prepare.py`'s `subprocess.run` to run in this process.

    More than one copy of `workflow/analysis/scripts/prepare.py` can be loaded under a different
    module name in the same test session (each file that exercises it loads its own, by path,
    under a name distinct from any other test's copy), so this patches every module whose file
    resolves to that one script, wherever it is in `sys.modules` by the time a test runs. Matching
    on the resolved path rather than the bare filename matters: `prepare.py` is also the filename
    of unrelated modules elsewhere in the repo (e.g. `srl/profiler/adapters/vllm/prepare.py`),
    which make their own real `subprocess.run` calls (such as `nvidia-smi` probes) that this
    stand-in cannot handle; matching by name alone would silently hijack those too, for the rest
    of the session, once any test imports one of them. Each matching module's own `subprocess`
    name binding is replaced with a stand-in, rather than patching `subprocess.run` itself, which
    is the same module object everywhere and would also redirect unrelated calls (such as
    `srl.telemetry.manifest.git_state`'s own `subprocess.run`).
    """
    stand_in = types.SimpleNamespace(run=_fake_prepare_subprocess_run)
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if file and Path(file).resolve() == ANALYSIS_PREPARE and hasattr(module, "subprocess"):
            monkeypatch.setattr(module, "subprocess", stand_in)
    yield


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
