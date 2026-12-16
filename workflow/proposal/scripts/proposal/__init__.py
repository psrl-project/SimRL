"""Proposal rounds: the record frozen at open, the ledger of what happened, and the review half every mode shares."""

import sys
from pathlib import Path

# `scope` reads the path classes through `tier_check`, which lives in the shared scripts directory. It is appended,
# never put first, so nothing there can shadow a module of this package.
_SHARED = str(Path(__file__).resolve().parents[3] / "_shared" / "scripts")
if _SHARED not in sys.path:
    sys.path.append(_SHARED)
