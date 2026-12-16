"""Paths shared by the replay and keyframe scripts, plus the pinned commit.

The keyframes cite a commit rather than the working tree, so every one of them
describes one reviewable state of the code. `pin()` exports that commit's `srl/`
into `docs/figures/.pinned/<commit>` and puts it first on `sys.path`, which lets
the replay run the committed code while the checkout carries uncommitted edits.

`srl/_engine_cpp*.so` is tracked, so `git archive` carries it and `pin()`'s
copy step is skipped: the archived file is already in place.
`_install_extension` still checks that it exports every name the pinned
`bindings.cc` binds, which catches a binding added, removed, or renamed since
that build. A copy, when one does happen, copies bytes rather than linking to
the original: another session rebuilds that file in place, and a replay
holding the mapped original would crash with it.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPLAY = Path(__file__).resolve().parent
FIGURES = REPLAY.parent
REPO = FIGURES.parents[1]
SCRIPTS = FIGURES
SIMRL = REPO
COMMIT = "d28b127"
PINNED_ROOT = FIGURES / ".pinned"
TRACES = REPLAY / "traces"
DEMO = REPO / "docs" / "_static" / "img" / "replay"

EXTENSION = "_engine_cpp.cpython-312-x86_64-linux-gnu.so"
BUILT_EXTENSION = SIMRL / "srl" / EXTENSION
"""Where `from srl._engine_cpp import ...` resolves in the checkout."""

if str(SCRIPTS) not in sys.path:
    # `canvas.py` lives one directory up and is shared with the other figure scripts.
    sys.path.insert(0, str(SCRIPTS))


def _bound_names(bindings: Path) -> set[str]:
    """Every name `bindings.cc` exports: each `.def*("name"` member, and each
    `class_` / `enum_` registered on the module as `(m, "name")`."""
    text = bindings.read_text(encoding="utf-8")
    names = set(re.findall(r'\.def[a-z_]*\(\s*"([A-Za-z_][A-Za-z0-9_]*)"', text))
    names |= set(re.findall(r'\(\s*m\s*,\s*"([A-Za-z_][A-Za-z0-9_]*)"', text))
    return names


_PROBE = """
import json, sys
sys.path.insert(0, sys.argv[1])
import srl._engine_cpp as m
assert m.__file__.startswith(sys.argv[1]), m.__file__
names = set(dir(m))
for value in vars(m).values():
    if isinstance(value, type):
        names |= {a for a in dir(value) if not a.startswith("__")}
print(json.dumps(sorted(names)))
"""


def _exported_names(root: Path) -> set[str]:
    """Import the pinned `srl._engine_cpp` in a child process and list its members.

    A child process because an extension can be initialised only once per
    process: pybind refuses to register the same types twice, so probing it here
    would make the real import fail later.
    """
    out = subprocess.run([sys.executable, "-c", _PROBE, str(root)],
                         capture_output=True, text=True, check=True).stdout
    return set(json.loads(out.strip().splitlines()[-1]))


def _install_extension(root: Path) -> dict:
    """Copy the built extension into the pinned package if it matches its sources.

    Returns a record of what was checked, for the trace metadata. The check is by
    name, which catches a binding added, removed or renamed since the build. A
    behavioural mismatch is what the replay's backend fingerprint is for.
    """
    target = root / "srl" / EXTENSION
    bindings = root / "srl" / "component" / "rollout" / "engine_cpp" / "bindings.cc"
    wanted = _bound_names(bindings)
    if not target.exists():
        shutil.copy2(BUILT_EXTENSION, target)
    exported = _exported_names(root)
    missing = sorted(wanted - exported)
    record = {
        "source": str(BUILT_EXTENSION.relative_to(SIMRL)),
        "md5": hashlib.md5(target.read_bytes()).hexdigest(),
        "bound_names": len(wanted),
        "missing_from_build": missing,
    }
    if missing:
        target.unlink()
        record["installed"] = False
    else:
        record["installed"] = True
    return record


def pin(commit: str = COMMIT) -> tuple[Path, dict]:
    """Export `srl/` at `commit` into `.pinned/`, install the C++ extension, and
    put the tree first on `sys.path`.

    Only the git-ignored `.pinned/` tree is written. Returns the root the tree was
    exported into, so a caller can assert that the module it imported really
    came from there, and the extension check record.
    """
    root = PINNED_ROOT / commit
    if not (root / "srl" / "simulator" / "simulator.py").exists():
        root.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(["git", "-C", str(SIMRL), "archive", commit, "srl"],
                                 capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(root)], input=archive, check=True)
    extension = _install_extension(root)
    path = str(root)
    if sys.path[0] != path:
        sys.path.insert(0, path)
    return root, extension
