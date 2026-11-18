"""Check that this session can produce a diagnosis, before any replay.

Every check is deterministic and read-only. Exit code is non-zero when a blocking check fails, so
an agent can gate on it.

Usage:
    python workflow/analysis/scripts/preflight.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Running this file directly puts its own directory at sys.path[0], which would shadow the
# standard library `select` module with the sibling script/select.py and break subprocess
# and matplotlib imports below.
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [entry for entry in sys.path if entry not in ("", _SCRIPT_DIR)]

ROOT = Path(__file__).resolve().parents[3]


def _import_pin():
    """Return the `pin` module of this tree, after putting the shared scripts directory on `sys.path`."""
    shared = str(ROOT / "workflow" / "_shared" / "scripts")
    if shared not in sys.path:
        sys.path.insert(0, shared)
    import pin

    return pin


def _check_environment_home(blocking: list[str], report: dict) -> None:
    """Confirm SIMRL_ENV_HOME is set and holds env/simrl.sh."""
    value = os.environ.get("SIMRL_ENV_HOME")
    if not value:
        blocking.append("SIMRL_ENV_HOME is not set. Export it to the directory that holds env/.")
        return
    env_home = Path(value)
    report["env_home"] = str(env_home)
    env_script = env_home / "env" / "simrl.sh"
    report["env_script"] = str(env_script)
    if not env_script.is_file():
        blocking.append(f"Environment script not found: {env_script}")


def _check_srl_root(blocking: list[str], report: dict) -> None:
    """Confirm `srl` was imported from the tree this script belongs to."""
    pin = _import_pin()
    imported = pin.import_report()
    report.update(imported)
    problem = pin.check_import_root(ROOT, imported)
    if problem:
        blocking.append(problem)


def _check_diagnosis_import(blocking: list[str]) -> None:
    """Confirm the diagnosis library this unit calls actually imports."""
    try:
        import srl.diagnosis  # noqa: F401
    except ImportError as exc:
        blocking.append(f"srl.diagnosis does not import: {exc}")


def _check_matplotlib_agg(blocking: list[str], report: dict) -> None:
    """Confirm matplotlib imports and accepts the headless Agg backend."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        report["matplotlib_backend"] = matplotlib.get_backend()
    except ImportError as exc:
        blocking.append(f"matplotlib does not import: {exc}")


def _check_scratch_root(blocking: list[str], report: dict) -> None:
    """Confirm the local scratch root of this code root, where replay traces go, is writable."""
    scratch_root = _import_pin().scratch_root()
    report["scratch_root"] = str(scratch_root)
    try:
        scratch_root.mkdir(parents=True, exist_ok=True)
        probe = scratch_root / ".preflight_probe"
        probe.write_text("ok")
        probe.unlink()
    except OSError as exc:
        blocking.append(f"Scratch root {scratch_root} is not writable: {exc}")


def main() -> int:
    """Run every check, print a JSON report, and return the process exit code."""
    blocking: list[str] = []
    warnings: list[str] = []
    report: dict = {}

    _check_environment_home(blocking, report)
    _check_srl_root(blocking, report)
    _check_diagnosis_import(blocking)
    _check_matplotlib_agg(blocking, report)
    _check_scratch_root(blocking, report)

    report["blocking"] = blocking
    report["warnings"] = warnings
    print(json.dumps(report, indent=2))
    return 1 if blocking else 0


if __name__ == "__main__":
    sys.exit(main())
