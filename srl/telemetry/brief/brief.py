"""`brief.json`: a deterministic, per-component, per-window summary of one run's telemetry.

Built purely from streams, never `instance_detail`. A converted real run gets one too.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import sections  # noqa: F401  (registers every brief section)
from .base import run_brief_sections
from .fleet import fleet_summary
from .windows import training_windows

SCHEMA = 1
DEFAULT_THRESHOLDS = {"kv_low": 0.5, "kv_high": 0.9, "min_segment_s": 1.0, "n_bins": 10, "straggler_s": 5.0}

_SECTION_NAMES = ("rollout", "router", "agent", "training", "buffer")


def build_brief(store, manifest: dict | None = None, thresholds: dict | None = None) -> dict:
    """
    Build the full brief of one run.

    Args:
        store: A finished run's log store.
        manifest: That run's manifest, if it has one (fills in `run.source`/`run.level`).
        thresholds: Overrides for any of `DEFAULT_THRESHOLDS`.

    Returns:
        dict: `schema`, `thresholds`, `windows` (one per training step, each `{"version", "t0", "t1",
            "duration_s", "wait_s", "active_s", "sections": {name: section.read() result},
            "skipped": {name: reason}}`), `fleet`, `run`.
    """
    merged_thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    windows = []
    t_start = (manifest.get("zoom") or {}).get("t0", 0.0) if manifest else 0.0
    for window in training_windows(store, t_start=t_start):
        present, skipped = run_brief_sections(store, window, merged_thresholds, _SECTION_NAMES)
        windows.append(
            {
                "version": window.version,
                "t0": window.t0,
                "t1": window.t1,
                "duration_s": window.duration_s,
                "wait_s": window.wait_s,
                "active_s": window.active_s,
                "sections": present,
                "skipped": skipped,
            }
        )
    span_s = manifest["span_s"] if manifest else (windows[-1]["t1"] if windows else 0.0)
    return {
        "schema": SCHEMA,
        "thresholds": merged_thresholds,
        "windows": windows,
        "fleet": fleet_summary(store, merged_thresholds["straggler_s"]),
        "run": {
            "span_s": span_s,
            "n_instances": manifest["n_instances"] if manifest else len({
                int(n.split("/", 1)[1]) for n in store.list_streams()
                if n.startswith("instance/") and n.split("/", 1)[1].isdigit()
            }),
            "source": manifest["source"] if manifest else None,
            "level": manifest["telemetry_level"] if manifest else None,
        },
    }


def write_brief(bundle_dir: Path, brief: dict) -> Path:
    """Write `bundle_dir/brief.json`."""
    path = Path(bundle_dir) / "brief.json"
    path.write_text(json.dumps(brief, indent=1, default=str))
    return path


def read_brief(bundle_dir: Path) -> dict:
    """Read a bundle's brief, or raise naming the directory that has none."""
    path = Path(bundle_dir) / "brief.json"
    if not path.is_file():
        raise FileNotFoundError(f"{bundle_dir} has no brief.json.")
    return json.loads(path.read_text())
