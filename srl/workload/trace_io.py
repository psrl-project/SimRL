"""The JSONL envelope shared by the joint and agentic trace formats.

A trace file is one `_meta` JSON object followed by one record per group. The two
formats differ in their header fields and record payloads, not in this envelope.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


def write_jsonl_trace(
    path: str | Path,
    header: dict[str, Any],
    records: Iterable[dict[str, Any]],
) -> Path:
    """Write a `_meta` header line followed by one JSON line per record.

    Args:
        path: Destination JSONL path. Parents are created.
        header: Header fields merged after `"_meta": True`.
        records: JSON-compatible records in file order.

    Returns:
        Path: The path written.
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"_meta": True, **header}) + "\n")
        for record in records:
            fh.write(json.dumps(record) + "\n")
    return output


def iter_trace_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield every non-header record in a trace, skipping blank lines.

    Args:
        path: Trace JSONL path.

    Yields:
        dict[str, Any]: One parsed record at a time.
    """
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "_meta" in record:
                continue
            yield record
