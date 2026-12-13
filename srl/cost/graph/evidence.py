"""Stable identities and JSON records shared by calibrated execution graphs."""

import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def digest(record: object) -> str:
    """Hash the canonical JSON representation used by both program formats."""
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def read(path: str | Path) -> Any:
    """Read a plain or compressed JSON record."""
    path = Path(path)
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


def save(path: str | Path, record: object) -> None:
    """Publish a complete record atomically on the destination filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with gzip.open(temp, "wt") if path.suffix == ".gz" else temp.open("w") as target:
            json.dump(record, target, sort_keys=True)
            target.write("\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
