"""Proposal rounds, from the command line: `python workflow/proposal/scripts/proposal [--root R] <command>`."""

from __future__ import annotations

import sys
from pathlib import Path

# `python workflow/proposal/scripts/proposal` puts this directory on `sys.path[0]`, not its parent, so the package
# would not be importable. The directory itself must leave the path too, so its modules cannot shadow others.
_PACKAGE_DIR = Path(__file__).resolve().parent
sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != _PACKAGE_DIR]
sys.path.insert(0, str(_PACKAGE_DIR.parent))

from proposal import commands  # noqa: E402

if __name__ == "__main__":
    sys.exit(commands.main())
