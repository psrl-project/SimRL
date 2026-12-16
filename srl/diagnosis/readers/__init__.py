"""Diagnosis readers.

Importing this package registers every reader in `READER_REGISTRY`. It imports every module in the
package rather than a fixed list, so adding a reader is adding a file and needs no edit here.
"""

from __future__ import annotations

from ..._discovery import import_package_modules
from .base import (
    READER_REGISTRY,
    RESERVED_KEYS,
    CrossSourceCheckError,
    MissingTelemetry,
    Reader,
    ReaderContext,
    ReaderRun,
    build_context,
    build_reader,
    register_reader,
    run_readers,
)

import_package_modules(__name__, __path__)

DEFAULT_READERS = ("attribution", "headroom", "fleet_state")
"""The readers `diagnose.build` runs when it is not told which to run."""

__all__ = [
    "DEFAULT_READERS",
    "READER_REGISTRY",
    "RESERVED_KEYS",
    "CrossSourceCheckError",
    "MissingTelemetry",
    "Reader",
    "ReaderContext",
    "ReaderRun",
    "build_context",
    "build_reader",
    "register_reader",
    "run_readers",
]
