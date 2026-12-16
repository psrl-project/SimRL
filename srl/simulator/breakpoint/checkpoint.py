"""Write a paused simulator to disk and read it back.

A breakpoint is a directory of three files. `state.pkl` holds the simulator and the
digest taken when it was saved. `code.json` maps every `srl` source file, and the
compiled engine extension, to the hash of its bytes. `breakpoint.json` holds plain
facts about the save for a person or an agent to read without unpickling, among
them the hash of `state.pkl` and of the code manifest. The JSON is written last, so
a directory without it is an interrupted save, and a failed save removes what it
wrote.

Loading checks three things. The code manifest is recomputed first, before anything else is
read, so that if either of the other two checks then fails, the raised error can say whether
the code has drifted since the save and name the files. The state file must match its recorded
hash before it is unpickled, so a truncated or damaged file is reported as such. The unpickled
state must match the digest taken at save. When the code manifest differs but the other two
checks pass anyway, that difference only warns, because other edits under `srl/` are usually
unrelated to the run, and the warning names the files so the reader can judge. A continuation
under different code is not a continuation of the coarse run.

Loading runs code from the pickle, so only load a breakpoint this checkout wrote.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import sys
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import srl
from srl.telemetry.levels import check_level

from .digest import state_digest

if TYPE_CHECKING:
    from srl.simulator.simulator import Simulator
    from srl.telemetry import JsonlStore

STATE_FILE = "state.pkl"
META_FILE = "breakpoint.json"
CODE_FILE = "code.json"
_LISTED = 10


def _digest_sha256(digest: dict) -> str:
    return hashlib.sha256(json.dumps(digest, sort_keys=True, default=repr).encode()).hexdigest()


def _code_manifest() -> dict[str, str]:
    """Map each `srl` source file and engine extension, by path under the package, to its sha256.

    A file that disappears or cannot be read between being listed and being hashed is recorded
    as changed rather than raised, with a note instead of a digest. Another session editing
    files under `srl/` while this one saves or loads is routine, and that must not turn into a
    hard failure here.
    """
    root = Path(srl.__file__).parent
    files = [*root.rglob("*.py"), *root.glob("_engine_cpp*.so")]
    manifest: dict[str, str] = {}
    for p in sorted(files):
        name = p.relative_to(root).as_posix()
        try:
            manifest[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError as err:
            manifest[name] = f"unreadable at manifest time: {err}"
    return manifest


def _manifest_sha256(manifest: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(sorted(manifest.items())).encode()).hexdigest()


def code_fingerprint(manifest: dict[str, str] | None = None) -> str:
    """Return the sha256 of a code manifest, the value a save records as `code_sha256`.

    Args:
        manifest: An already-computed manifest to hash, from a caller that just took one
            itself and must not drift from it by taking a second, separate pass over every
            source file. Omit it to read a fresh manifest from disk now.
    """
    if manifest is None:
        manifest = _code_manifest()
    return _manifest_sha256(manifest)


def _code_drift(saved: dict[str, str], now: dict[str, str]) -> str | None:
    """Describe how `now` differs from `saved`, or return None when they are the same."""
    added = sorted(set(now) - set(saved))
    removed = sorted(set(saved) - set(now))
    changed = sorted(name for name in set(saved) & set(now) if saved[name] != now[name])
    if not (added or removed or changed):
        return None

    def listed(label: str, names: list[str]) -> str:
        if not names:
            return ""
        more = f" and {len(names) - _LISTED} more" if len(names) > _LISTED else ""
        return f" {label}: {', '.join(names[:_LISTED])}{more}."

    return (
        f"The srl code differs from the code this breakpoint was written under: "
        f"{len(added)} added, {len(removed)} removed, {len(changed)} changed."
        f"{listed('Changed', changed)}{listed('Added', added)}{listed('Removed', removed)}"
        f" The continuation then runs under different code than the file was written under."
    )


class _HashingWriter:
    """A write-only file that hashes what passes through it."""

    def __init__(self, handle) -> None:
        self._handle = handle
        self.sha256 = hashlib.sha256()

    def write(self, data) -> int:
        self.sha256.update(data)
        return self._handle.write(data)


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
    except json.JSONDecodeError as err:
        raise ValueError(f"{path} is not valid JSON, so this breakpoint is damaged: {err}.") from err
    if not isinstance(value, dict):
        raise ValueError(f"{path} does not hold a JSON object, so this breakpoint is damaged.")
    return value


def _require_settled(sim: "Simulator") -> None:
    """Refuse a simulator that is between a speculation and its decision, or mid-round."""
    holding = [comp.kind.name for comp in sim.components.values() if comp.has_speculation]
    if holding or sim._pause_target != math.inf or not sim._settled:
        raise ValueError(
            f"A breakpoint is only taken where the engine is settled, as `run_until` leaves it. "
            f"Components holding a speculation: {holding}. Pause target: {sim._pause_target}. "
            f"Settled: {sim._settled}. A simulator reads as unsettled either because it is "
            f"between a speculation and its decision, or because the last `run_until` call "
            f"raised partway through a round (a `KeyboardInterrupt` or a policy exception) "
            f"and never reached a `Pause` or a `SimResult`, leaving the round incomplete."
        )


def save_breakpoint(sim: "Simulator", path: Path) -> Path:
    """Write `sim`, which must be paused, to the directory `path`.

    A save that fails removes the files it wrote, and the directory if it created it.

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
    created = not path.exists()
    path.mkdir(parents=True, exist_ok=True)
    written = [path / (STATE_FILE + ".part"), path / STATE_FILE, path / CODE_FILE]
    done = False
    try:
        digest = state_digest(sim)
        with written[0].open("wb") as handle:
            writer = _HashingWriter(handle)
            pickle.dump({"sim": sim, "digest": digest}, writer, protocol=5)
        written[0].replace(written[1])
        manifest = _code_manifest()
        written[2].write_text(json.dumps(manifest, indent=1))
        meta = {
            "t": max(sim.t, sim._paused_at),
            "train_version": sim.train_version,
            "n_versions": sim.cfg.n_versions,
            "backend": sim._backend,
            "level": sim.cfg.telemetry_level,
            "digest_sha256": _digest_sha256(digest),
            "state_sha256": writer.sha256.hexdigest(),
            "code_sha256": code_fingerprint(manifest),
            "srl_path": str(Path(srl.__file__).parent),
            "python": sys.version.split()[0],
        }
        (path / META_FILE).write_text(json.dumps(meta, indent=1))
        done = True
    finally:
        if not done:
            for leftover in written:
                leftover.unlink(missing_ok=True)
            if created:
                path.rmdir()
    return path


def load_breakpoint(path: Path, *, store: "JsonlStore | None" = None, level: str | None = None) -> "Simulator":
    """Read the simulator in the breakpoint at `path`, ready to continue.

    The arguments are checked against `breakpoint.json` before the state file is
    read. If the srl code now on disk differs from the code recorded at save, that
    is noted before the state is touched. The state file is then hashed before it
    is unpickled. If the hash check, the unpickle, or the digest check then fails
    and the code had drifted, the raised error names the files that changed,
    since that drift is a likely cause. If every check passes despite the drift,
    a `UserWarning` names how many files differ and which, since the continuation
    then runs under different code. A breakpoint without `code.json` is not
    checked for code.

    Args:
        path: A directory `save_breakpoint` wrote.
        store: Where the continued run writes. Probes are attached by the caller
            afterwards with `attach_probes`, which needs a real store.
        level: The telemetry level to continue under. Defaults to the one saved.
            Pass `"off"` to inspect a paused run without writing anything.

    Returns:
        Simulator: The saved simulator, observed as asked.

    Raises:
        ValueError: If `level` is unknown, if a level that writes is given no
            store, if a store is given with level `off`, if `path` does not exist,
            is not a directory, has no `breakpoint.json` (an interrupted save or
            not a breakpoint) or no `state.pkl`, if a JSON file is not valid, if
            `state.pkl` does not match its recorded hash, or if the loaded state
            does not match the digest taken when it was saved. The message
            includes the drifted files when code drift is the likely cause.
    """
    path = Path(path)
    if not path.exists():
        raise ValueError(f"{path} does not exist.")
    if not path.is_dir():
        raise ValueError(f"{path} is not a directory, and a breakpoint is one.")
    if not (path / META_FILE).is_file():
        raise ValueError(f"{path} has no {META_FILE}, so it is an interrupted save or not a breakpoint.")
    meta = _read_json(path / META_FILE)
    for key in ("level", "state_sha256"):
        if key not in meta:
            raise ValueError(f"{path / META_FILE} has no {key!r}, so this breakpoint is damaged.")
    if level is not None:
        check_level(level)
    effective = meta["level"] if level is None else level
    if effective != "off" and store is None:
        raise ValueError(
            f"Level {effective!r} writes streams, so it needs a store to write them to. "
            f"Pass level='off' to inspect the run without writing."
        )
    if effective == "off" and store is not None:
        raise ValueError(
            "A store was given but the level is 'off', so the store would receive nothing. "
            "Pass a level that writes, such as 'standard' or 'full'."
        )
    state_path = path / STATE_FILE
    if not state_path.is_file():
        raise ValueError(f"{path} has {META_FILE} but no {STATE_FILE}, so this breakpoint is damaged.")

    # Computed before the state is touched, so that a failure anywhere below can report
    # whether the code has drifted, which is often the actual cause of that failure.
    drift = None
    if (path / CODE_FILE).is_file():
        drift = _code_drift(_read_json(path / CODE_FILE), _code_manifest())

    try:
        blob = state_path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != meta["state_sha256"]:
            raise ValueError(f"{state_path} is corrupt or truncated: it does not match the hash recorded at save.")
        saved = pickle.loads(blob)
        sim = saved["sim"]
        if state_digest(sim) != saved["digest"]:
            raise ValueError(
                "The loaded state does not match the digest taken when it was saved, "
                "so this checkout reads the saved state differently than the one that wrote it."
            )
    except Exception as err:
        if drift is None:
            raise
        message = f"{err} {drift} The code drift above is likely why this load failed."
        try:
            raise type(err)(message) from err
        except TypeError:
            raise RuntimeError(message) from err

    if drift is not None:
        warnings.warn(drift, UserWarning, stacklevel=2)
    sim.attach_telemetry(store, effective)
    return sim
