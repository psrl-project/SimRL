"""The manifest of a run bundle: what produced the run and which streams it holds.

A bundle is `<dir>/manifest.json`, `<dir>/logs/` and `<dir>/plots/`. Simulated and converted real runs
both write one, so every tool downstream reads one kind of directory.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from .store import JsonlStore

SCHEMA = 1
SOURCES = ("sim", "verl", "psrl")
CODE_FINGERPRINT_ENV = "SIMRL_CODE_FINGERPRINT"
CODE_ROOT_ENV = "SIMRL_CODE_ROOT"
_REPO = Path(__file__).resolve().parents[2]


def git_state() -> dict | None:
    """The head and dirtiness of the repository holding `srl`, or None outside a git checkout."""
    try:
        head = subprocess.run(
            ["git", "-C", str(_REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(_REPO), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"head": head, "dirty": bool(dirty)}


def code_state() -> dict:
    """
    The fingerprint of the code `pin` pinned this process to and the tree it came from, None when it did not.

    Raises:
        RuntimeError: When the process is pinned to code and a tree, and this `srl` is not under that tree.
    """
    fingerprint, root = os.environ.get(CODE_FINGERPRINT_ENV), os.environ.get(CODE_ROOT_ENV)
    here = Path(__file__).resolve()
    if fingerprint and root and not here.is_relative_to(Path(root).resolve()):
        raise RuntimeError(
            f"This process is pinned to the code {fingerprint[:12]} under {root} but srl was imported from "
            f"{here.parents[1]}, so its results would carry a fingerprint they did not run on."
        )
    return {"fingerprint": fingerprint, "root": root}


def _line_counts(logs: Path) -> dict[str, int]:
    store = JsonlStore(logs)
    return {stream: sum(1 for _ in store.iter(stream)) for stream in store.list_streams()}


def write_manifest(
    bundle_dir: Path,
    *,
    source: str,
    level: str | None,
    config: dict | None,
    n_instances: int,
    span_s: float,
    gated: dict | None,
    origin: str | None = None,
    zoom: dict | None = None,
) -> Path:
    """
    Write `bundle_dir/manifest.json` after `bundle_dir/logs` is complete.

    Args:
        bundle_dir (Path): The run's output directory.
        source (str): `sim`, `verl` or `psrl`.
        level (str | None): The telemetry level of a simulated run. None for a converted real run.
        config (dict | None): The resolved config of a simulated run.
        n_instances (int): Rollout instances.
        span_s (float): Span of the run in its own clock.
        gated (dict | None): `srl.simulator.measure.gated_values` of a simulated run, which a rerun must reproduce.
        origin (str | None): The raw log directory a real run was converted from.
        zoom (dict | None): The parent run and instant this bundle zoomed in on, or None if it is not a zoom.

    Returns:
        Path: The manifest written.
    """
    if source not in SOURCES:
        raise ValueError(f"Unknown source {source!r}. Choose one of {', '.join(SOURCES)}.")
    manifest = {
        "schema": SCHEMA,
        "source": source,
        "telemetry_level": level,
        "streams": _line_counts(Path(bundle_dir) / "logs"),
        "config": config,
        "git": git_state(),
        "code": code_state(),
        "n_instances": n_instances,
        "span_s": span_s,
        "gated": gated,
        "origin": origin,
        "zoom": zoom,
    }
    path = Path(bundle_dir) / "manifest.json"
    path.write_text(json.dumps(manifest, indent=1, default=str))
    return path


def read_manifest(bundle_dir: Path) -> dict:
    """Read a bundle's manifest, or raise naming the directory that has none."""
    path = Path(bundle_dir) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{bundle_dir} has no manifest.json, so it is not a run bundle.")
    return json.loads(path.read_text())
