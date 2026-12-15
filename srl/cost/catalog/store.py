"""Immutable JSON objects and an atomically published deployment index."""

from __future__ import annotations

import re
from pathlib import Path

from srl.cost.graph.evidence import digest, read, save
from srl.cost.graph.operators import OperatorGraph

SCHEMA = "simrl.catalog.v1"


class ObjectStore:
    def __init__(self, root):
        self.root = Path(root)
        self.orders = {}

    def path(self, kind, key):
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid catalog object identity.")
        return self.root / kind / f"{key}.json.gz"

    def put(self, kind, value):
        key = digest(value)
        path = self.path(kind, key)
        if not path.exists():
            save(path, value)
        else:
            self.get(kind, key)
        return key

    def get(self, kind, key):
        value = read(self.path(kind, key))
        if digest(value) != key:
            raise ValueError(f"Catalog integrity failure in {kind}/{key}.")
        return value

    def order(self, key):
        if key not in self.orders:
            self.orders[key] = OperatorGraph.restore(self.get("fragments", key))
        return self.orders[key]

    def index(self, version=None):
        key = read(self.root / "catalog.json")["version"] if version is None else version
        body = self.get("versions", key)
        if body["schema"] != SCHEMA:
            raise ValueError("Unsupported graph catalog version.")
        return key, body["deployments"]


def partition(record, fields):
    """Split records without modifying the source or filling absent optional fields."""
    selected = {k: v for k, v in record.items() if k in fields}
    other = {k: v for k, v in record.items() if k not in fields}
    return selected, other
