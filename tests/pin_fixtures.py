"""The code identity a hand-built row or bundle must carry to be re-run in this process."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow" / "_shared" / "scripts"))

import pin  # noqa: E402


def this_code() -> dict:
    """Return the identity a hand-built row or bundle carries, the code this test process is pinned to."""
    return {"fingerprint": os.environ[pin.ENV_FINGERPRINT]}
