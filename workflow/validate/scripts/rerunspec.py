"""Record, on every summary row, enough to re-run exactly that row.

A sweep keeps telemetry off because the per-instance streams dominate disk and
most rows are never inspected. The analysis unit therefore re-runs the few rows
it wants with logging on, which is exact because the simulator is
deterministic, and gates the re-run by comparing it against the original row.

Every experiment driver exposes:

    build(spec: dict, output_dir: Path | None) -> tuple[Simulator, int]

returning an unstarted `Simulator` and the instance count `collect.measure`
needs. `output_dir` of None means the driver leaves the telemetry
level as the sweep had it, and a path means it runs at level `full` there, which
writes both `instance/*` and `instance_detail/*`, because diagnosis reads the latter.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


def row_id(point: str, arm: str) -> str:
    """
    Return the stable identifier of one row.

    Args:
        point (str): Workload point name.
        arm (str): Arm name.

    Returns:
        str: `"<point>/<arm>"`, the key the analysis unit selects rows by.
    """
    return f"{point}/{arm}"


def rerun_field(script: Path, spec: dict[str, Any], root: Path) -> dict[str, Any]:
    """
    Return the `rerun` field for a row.

    Args:
        script (Path): The driver that can rebuild this row.
        spec (dict): Keyword state `build` needs to reproduce the row exactly.
        root (Path): Repository root, used to store a relative path.

    Returns:
        dict: `{"script": <repo-relative posix path>, "script_sha256": <sha256 of the driver's bytes>, "spec": spec}`.
            The driver is gitignored and so not in the code fingerprint, and the hash is what shows two rows were
            built by the same file.

    Raises:
        ValueError: When `script` is not inside `root`, since a row must stay
            re-runnable from a fresh checkout.
        FileNotFoundError: When `script` does not exist.
    """
    try:
        relative = Path(script).resolve().relative_to(Path(root).resolve())
    except ValueError as error:
        raise ValueError(f"Rerun script {script} is outside the repository at {root}.") from error
    digest = hashlib.sha256(Path(script).read_bytes()).hexdigest()
    return {"script": relative.as_posix(), "script_sha256": digest, "spec": dict(spec)}


def attach(
    rows: list[dict[str, Any]],
    script: Path,
    specs: dict[str, dict[str, Any]],
    root: Path,
    code: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Add `row_id`, `rerun` and `code` to every row.

    Args:
        rows (list[dict]): Rows carrying at least `point` and `arm`.
        script (Path): The driver that built them.
        specs (dict): `build` spec per row id.
        root (Path): Repository root.
        code (dict): The identity of the code that produced the rows, from `identity.launched_identity()`.

    Returns:
        list[dict]: New rows, each with `row_id`, `rerun` and `code` added.

    Raises:
        KeyError: When a row has no spec, since a row that cannot be re-run cannot be
            diagnosed later and silently dropping it would hide that.
        ValueError: When `code` carries no fingerprint, so no re-run could be checked against it.
    """
    if not code or not code.get("fingerprint"):
        raise ValueError(f"Rows need a code fingerprint from identity.launched_identity, got {code!r}.")
    out = []
    for row in rows:
        key = row_id(row["point"], row["arm"])
        if key not in specs:
            raise KeyError(f"No rerun spec for row {key}.")
        out.append({**row, "row_id": key, "rerun": rerun_field(script, specs[key], root), "code": dict(code)})
    return out
