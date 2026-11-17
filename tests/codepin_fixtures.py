"""The code identity a hand-built row or bundle must carry to be replayed in this process."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow" / "_shared" / "scripts"))

import codepin  # noqa: E402


def this_code() -> dict:
    """Return the identity a hand-built row or bundle carries, the commit this test process is pinned to."""
    return {"commit": os.environ[codepin.ENV_COMMIT]}
