"""Write a paused simulator to disk and read it back.

A breakpoint is a directory of two files. `state.pkl` holds the simulator and the
digest taken when it was saved, and `breakpoint.json` holds plain facts about it
for a person or an agent to read without unpickling. The JSON is written last, so
a directory with a state file but no JSON is an interrupted save.

Loading runs code from the pickle, so only load a breakpoint this checkout wrote.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from .digest import state_digest

if TYPE_CHECKING:
    from srl.simulator.simulator import Simulator
    from srl.telemetry import JsonlStore

STATE_FILE = "state.pkl"
META_FILE = "breakpoint.json"


def _digest_sha256(digest: dict) -> str:
    return hashlib.sha256(json.dumps(digest, sort_keys=True, default=repr).encode()).hexdigest()


def _require_settled(sim: "Simulator") -> None:
    """Refuse a simulator that is between a speculation and its decision."""
    holding = [comp.kind.name for comp in sim.components.values() if comp.has_speculation]
    if holding or sim._pause_target != math.inf:
        raise ValueError(
            f"A breakpoint is only taken where the engine is settled, as `run_until` leaves it. "
            f"Components holding a speculation: {holding}. Pause target: {sim._pause_target}."
        )


def save_breakpoint(sim: "Simulator", path: Path) -> Path:
    """Write `sim`, which must be paused, to the directory `path`.

    Args:
        sim: A simulator left where `run_until` returned a `Pause`.
        path: A directory that does not hold a breakpoint yet.

    Returns:
        Path: `path`.

    Raises:
        ValueError: If the simulator is not settled.
        FileExistsError: If `path` already holds a breakpoint.
    """
    _require_settled(sim)
    path = Path(path)
    if (path / META_FILE).exists():
        raise FileExistsError(f"{path} already holds a breakpoint.")
    path.mkdir(parents=True, exist_ok=True)
    digest = state_digest(sim)
    staging = path / (STATE_FILE + ".part")
    with staging.open("wb") as handle:
        pickle.dump({"sim": sim, "digest": digest}, handle, protocol=5)
    staging.replace(path / STATE_FILE)
    meta = {
        "t": sim.t,
        "train_version": sim.train_version,
        "n_versions": sim.cfg.n_versions,
        "backend": sim._backend,
        "level": sim.cfg.telemetry_level,
        "digest_sha256": _digest_sha256(digest),
        "python": sys.version.split()[0],
    }
    (path / META_FILE).write_text(json.dumps(meta, indent=1))
    return path


def load_breakpoint(path: Path, *, store: "JsonlStore | None" = None, level: str | None = None) -> "Simulator":
    """Read the simulator in the breakpoint at `path`, ready to continue.

    Args:
        path: A directory `save_breakpoint` wrote.
        store: Where the continued run writes. Probes are attached by the caller
            afterwards with `attach_probes`, which needs a real store.
        level: The telemetry level to continue under. Defaults to the one saved.

    Returns:
        Simulator: The saved simulator, observed as asked.

    Raises:
        ValueError: If the save was interrupted, if a level that writes is
            given no store, or if the loaded state does not match the digest
            taken when it was saved.
    """
    path = Path(path)
    if not (path / META_FILE).is_file():
        raise ValueError(f"{path} is an interrupted save: it has no {META_FILE}.")
    with (path / STATE_FILE).open("rb") as handle:
        saved = pickle.load(handle)
    sim = saved["sim"]
    level = sim.cfg.telemetry_level if level is None else level
    if level != "off" and store is None:
        raise ValueError(f"Level {level!r} writes streams, so it needs a store to write them to.")
    if state_digest(sim) != saved["digest"]:
        raise ValueError(
            "The loaded state does not match the digest taken when it was saved, "
            "so this checkout reads the saved state differently than the one that wrote it."
        )
    sim.attach_telemetry(store, level)
    return sim
