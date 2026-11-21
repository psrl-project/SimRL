"""Rerun one window of a coarse bundle alone, at a chosen telemetry level, with probes attached.

An analysis agent picks one training window out of a coarse simulated bundle's brief. This
script rebuilds the run the bundle came from, fast-forwards it silently to the window's start,
switches on telemetry at the chosen level there (full by default), and runs it to the window's end.
The result is a small bundle whose `train` rows for that window must equal the parent's, which the
existing brief/diff/hypothesis tooling reads exactly like any other bundle. Readers named with `--reader`
run on the span's own streams and write `diagnosis.json` beside its brief.

Two kinds of parent config are rebuilt: a `{script, spec}` row (as `prepare.py --row` writes),
rebuilt through the driver the row names, and a resolved Hydra config (as a CLI run writes),
rebuilt through `srl.cli.main.build_simulator`.

Usage, where `<workspace>` is the dev workspace (or `root`) holding the code the bundle was produced on:
    python workflow/_shared/scripts/workspace run <workspace> -- \\
        python workflow/analysis/scripts/zoom.py --bundle outputs/analysis/session1/bundle \\
        --window 3 --probe session_hung --out /tmp/simrl_zoom/z3
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import shutil
import sys
import tempfile
import uuid
import warnings
from pathlib import Path
from typing import Any

from srl.component.rollout.backend import BACKENDS
from srl.simulator import Simulator
from srl.simulator.breakpoint import Pause, code_fingerprint, load_breakpoint, save_breakpoint
from srl.telemetry.brief.brief import build_brief, write_brief
from srl.telemetry.brief.brief import read_brief as _read_brief
from srl.telemetry.levels import check_level
from srl.telemetry.manifest import read_manifest, write_manifest
from srl.telemetry.store import JsonlStore
from srl.visualizer.plots import SimPlotter

ROOT = Path(__file__).resolve().parents[3]
_SHARED = str(ROOT / "workflow" / "_shared" / "scripts")
if _SHARED not in sys.path:
    sys.path.insert(0, _SHARED)

from workspace import identity  # noqa: E402

_RESOLVED_BACKENDS = tuple(name for name in BACKENDS if name != "auto")


class NotZoomable(ValueError):
    """The bundle carries nothing a simulator can be rebuilt from."""


class ZoomDivergence(RuntimeError):
    """The zoomed window did not reproduce its parent's training."""


def _load(name: str, path: Path):
    """Load a script by path. The scripts under this directory are not a package."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _rebuild_from_script(config: dict, root: Path) -> Simulator:
    """Build an unstarted simulator from a `{script, spec}` row config, at level off."""
    script = identity.code_root(root) / config["script"]
    driver = _load(f"zoom_driver_{abs(hash(script))}", script)
    tmp_dir = Path(tempfile.mkdtemp(prefix="zoom_rebuild_"))
    try:
        sim, _ = driver.build(config["spec"], tmp_dir)
        old_store = sim.telemetry.store
        sim.attach_telemetry(None, "off")
        if old_store is not None:
            old_store.close()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return sim


def _rebuild_from_hydra(config: dict) -> Simulator:
    """Build an unstarted simulator from a resolved Hydra config, at level off."""
    from omegaconf import OmegaConf

    from srl.cli.main import build_simulator

    cfg = OmegaConf.create(config)
    cfg.telemetry.level = "off"
    return build_simulator(cfg, None)


def _rebuild(manifest: dict, root: Path) -> Simulator:
    """An unstarted simulator for this bundle's run, at level off with no store."""
    config = manifest["config"]
    if "script" in config and "spec" in config:
        return _rebuild_from_script(config, root)
    return _rebuild_from_hydra(config)


def _resolve_window(
    bundle: Path, window: int | None, t0: float | None, t1: float | None
) -> tuple[float, float, int | None]:
    """(t0, t1, version), from a brief window index or from explicit times."""
    if window is not None:
        if t0 is not None or t1 is not None:
            raise ValueError(
                f"window={window!r} was given together with t0={t0!r} and/or t1={t1!r}. "
                f"zoom needs either window=, or both t0= and t1=, not a mix."
            )
        brief = _read_brief(bundle)
        chosen = brief["windows"][window]
        return float(chosen["t0"]), float(chosen["t1"]), int(chosen["version"])
    if t0 is None or t1 is None:
        raise ValueError("zoom needs either window= or both t0= and t1=.")
    return float(t0), float(t1), None


def _compare_train_rows(mine: list[dict], theirs: dict[int, dict]) -> None:
    """Raise ZoomDivergence naming the first differing version and field."""
    for row in mine:
        version = row["version"]
        parent_row = theirs.get(version)
        if parent_row is None:
            raise ZoomDivergence(f"Version {version} has no matching parent train row.")
        for key in sorted(row.keys() & parent_row.keys()):
            if row[key] != parent_row[key]:
                raise ZoomDivergence(
                    f"Version {version} diverged from its parent in {key!r}: "
                    f"zoom={row[key]!r} parent={parent_row[key]!r}."
                )


def _landed(result: Any, t: float, when: str) -> float:
    """Where `run_until(t)` stopped. It pauses exactly at `t`, with two exceptions that report a
    later time: a `t` exactly on a training publish, and an instance clock already past `t`.
    Never earlier than `t`. A run that ended first is refused."""
    if not isinstance(result, Pause) or result.t < t:
        raise ValueError(f"run_until({t!r}) did not pause at or after the {when}: got {result!r}.")
    return result.t


def _breakpoint_dir(bundle: Path) -> Path:
    return bundle / "breakpoints"


def _breakpoint_name(t: float) -> str:
    """A directory name for a requested span start `t` that round trips through `float` and is shell safe."""
    return f"t_{t!r}"


def _has_breakpoint_at(bundle: Path, t: float) -> bool:
    return (_breakpoint_dir(bundle) / _breakpoint_name(t) / "breakpoint.json").is_file()


def _newest_breakpoint_at_or_before(bundle: Path, t0: float) -> Path | None:
    """The breakpoint directory with the largest recorded `t` at or before `t0`, if any.

    One saved by an earlier zoom of the same requested start also qualifies. Its recorded `t` is
    where that zoom landed, which is `t0` itself except when `t0` fell exactly on a training
    publish or an instance clock was already past it, and a pause at `t0` lands there again.
    An entry whose `breakpoint.json` cannot be read or parsed is skipped rather than raised on,
    since this is only picking a candidate to try, not using one yet.
    """
    root = _breakpoint_dir(bundle)
    if not root.is_dir():
        return None
    best_t: float | None = None
    best_path: Path | None = None
    for entry in root.iterdir():
        try:
            t = float(json.loads((entry / "breakpoint.json").read_text())["t"])
        except Exception:
            continue
        same_request = entry.name == _breakpoint_name(t0)
        if (t <= t0 or same_request) and (best_t is None or t > best_t):
            best_t, best_path = t, entry
    return best_path


def _start_from_cache(bundle: Path, t0: float) -> tuple[Simulator | None, Path | None, float | None]:
    """A simulator paused at or just after `t0`, continued from the newest usable breakpoint, with
    where it landed.

    Returns `(None, None, None)` on anything from no breakpoint directory to a stale fingerprint
    to a corrupt or drifted save, each ignored rather than raised, since a cache problem here
    must only cost the time this function spent, never correctness. The fidelity gate the
    caller runs afterward is what makes a cache-started zoom safe, not this function.
    """
    path = _newest_breakpoint_at_or_before(bundle, t0)
    if path is None:
        return None, None, None
    try:
        meta = json.loads((path / "breakpoint.json").read_text())
        if meta.get("code_sha256") != code_fingerprint():
            return None, None, None
        if not (isinstance(meta.get("n_versions"), int) and meta["n_versions"] > 0):
            return None, None, None
        if meta.get("backend") not in _RESOLVED_BACKENDS:
            return None, None, None
        saved_t = float(meta["t"])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sim = load_breakpoint(path, level="off")
        landed = _landed(sim.run_until(t0), t0, "span start") if saved_t < t0 else saved_t
        return sim, path, landed
    except Exception:
        return None, None, None


def _run_readers(sim: Simulator, bundle: Path, readers: tuple[str, ...], plugin_dir: Path) -> dict:
    """Run `readers` on the zoom's own streams while `sim` is still in memory, and write `diagnosis.json`.

    Each reader runs alone, in order, so one reader's exception never stops the others or discards the
    zoom. A failure is recorded under the reader's name as `ExceptionType: message`, never raised. A
    span that starts mid-run holds requests whose timelines began before it, so a reader that needs the
    phase reconstruction can fail its cross-source checks there. That failure is recorded, never hidden.

    Loading the scratch plugins from `plugin_dir` and loading the readers that do not depend on it
    are two separate concerns. A scratch plugin that fails to import is recorded once, in
    `scratch_load_error`, but does not by itself fail a reader whose own registration did not depend
    on the broken file: a reader named in `readers` whose plugin file was among the failures is
    simply absent from the registry, which the per-reader lookup already turns into a `KeyError` that
    `readers_failed` records like any other reader exception.

    `diagnosis.json` holds the sections the readers produced, `checks`, `requested`, `readers_ran`,
    `readers_skipped`, `readers_failed` and `scratch_load_error`. `readers_failed` is always a mapping
    of reader name to message, empty when nothing failed. `scratch_load_error` is `None` when the
    scratch directory loaded cleanly. The reconstruction's own cross-source checks are listed once the
    readers have run, because the reconstruction is built on first read.
    """
    diagnose = _load("zoom_diagnose", ROOT / "workflow" / "analysis" / "scripts" / "diagnose.py")
    sections: dict = {}
    checks: list = []
    ran: list[str] = []
    skipped: dict[str, str] = {}
    failed: dict[str, str] = {}

    def _record(name: str, error: Exception) -> None:
        failed[name] = f"{type(error).__name__}: {error}"

    scratch_error: str | None = None
    try:
        diagnose.load_scratch(plugin_dir)
    except Exception as error:
        scratch_error = f"{type(error).__name__}: {error}"

    try:
        ctx = diagnose.context(sim, bundle / "logs")
    except Exception as error:
        for name in readers:
            _record(name, error)
    else:
        for name in readers:
            try:
                run = diagnose.run_readers(ctx, [name])
            except Exception as error:
                _record(name, error)
                continue
            sections.update(run.sections)
            checks.extend(dataclasses.asdict(check) for check in run.checks)
            ran.extend(run.ran)
            skipped.update(run.skipped)
        if ctx.reconstructed:
            checks[:0] = (dataclasses.asdict(check) for check in ctx.checks)

    payload = {
        "checks": checks,
        **sections,
        "requested": list(readers),
        "readers_ran": ran,
        "readers_skipped": skipped,
        "readers_failed": failed,
        "scratch_load_error": scratch_error,
    }
    (bundle / "diagnosis.json").write_text(json.dumps(payload, indent=1, default=str))
    return {"ran": ran, "skipped": skipped, "failed": failed, "scratch_load_error": scratch_error}


def zoom(
    bundle: Path,
    out: Path,
    *,
    window: int | None = None,
    t0: float | None = None,
    t1: float | None = None,
    probes: tuple[str, ...] = (),
    level: str = "full",
    readers: tuple[str, ...] = (),
    root: Path = ROOT,
    cache: bool = True,
    plugin_dir: Path | None = None,
) -> dict:
    """
    Rerun one window of `bundle` alone, at telemetry `level`, into `out`.

    Args:
        bundle: A simulated bundle (manifest `source` is `sim`) to zoom into.
        out: Where the zoom bundle is written.
        window: A brief window index. Mutually exclusive with `t0`/`t1`.
        t0: Explicit window start, instead of `window`.
        t1: Explicit window end, instead of `window`.
        probes: Registered probe names to attach for the window, each writing `probe/<name>`.
        level: Telemetry level for the span, `standard` or `full`.
        readers: Registered reader names to run on the span, whose result goes to `diagnosis.json`.
        root: Repository root a `{script, spec}` config's `script` is relative to. A process that `workspace run`
            started looks it up in the workspace it runs in instead.
        cache: When true, start from a saved breakpoint of this bundle's prefix at or before the
            window start, or one saved by an earlier zoom of this same requested start even if its
            own recorded time landed slightly after it, when one exists for the current code, and
            leave a breakpoint at the window start behind for a later zoom to start from.
        plugin_dir: Where scratch plugins live. Probes are loaded from its `probes/` subdirectory and
            readers from its `readers/` subdirectory. None means `workflow/analysis/experiments/` under
            the code root, a workspace.

    Returns:
        dict: `bundle`, `t0` and `t1` (where the span actually started and ended, which is
            what was asked except at a training publish or an instance clock already past it),
            `requested_t0` and `requested_t1` (what was asked), `version` (None for an
            explicit `t0`/`t1` window),
            `fidelity`, `from_breakpoint` (the breakpoint path this zoom started from,
            or `None` when it rebuilt the prefix from the manifest instead), `level`, and
            `readers` (`None` when none was asked for, else `ran`, `skipped`, `failed` and
            `scratch_load_error`).
            `failed` is always a dict of reader name to `ExceptionType: message` for each reader
            that raised, empty when none did. `scratch_load_error` is `ExceptionType: message` when
            loading the scratch plugins from `plugin_dir` failed, else `None`; it never by itself fails
            a reader that does not depend on the broken scratch file. A reader failing never fails the zoom.

    Raises:
        NotZoomable: `bundle`'s manifest has a source other than `sim`, or no config.
        ValueError: A window index or explicit `t0`/`t1` was given wrongly, `level` is `off` or
            unknown, or `run_until` ended the run before a requested bound, or the start landed at or past the
            requested end.
        IndexError: `window` is outside the bundle's brief.
        ZoomDivergence: The zoomed window's `train` rows do not match the parent's.
        CodeMismatch: When the bundle carries no code identity, or the code of this workspace changed after the
            bundle was recorded.
    """
    check_level(level)
    if level == "off":
        raise ValueError("A zoom at level off writes nothing to read. Use standard or full.")
    bundle = Path(bundle)
    out = Path(out)
    root = Path(root)
    bundle_resolved = bundle.resolve()
    out_resolved = out.resolve()
    if out_resolved == bundle_resolved or out_resolved.is_relative_to(bundle_resolved):
        raise ValueError(
            f"out ({out_resolved}) is {bundle_resolved} or a path inside it. Zooming there "
            f"would overwrite the parent bundle at {bundle_resolved} before the fidelity "
            f"compare could read it back, destroying it."
        )
    manifest = read_manifest(bundle)
    if manifest["source"] != "sim" or manifest.get("config") is None:
        has_config = manifest.get("config") is not None
        raise NotZoomable(
            f"{bundle} is not zoomable: source={manifest['source']!r}, "
            f"config={'present' if has_config else 'missing'}."
        )
    identity.same_code(manifest.get("code"), f"The bundle {bundle}")
    requested_t0, requested_t1, version = _resolve_window(bundle, window, t0, t1)

    from_breakpoint = None
    sim = None
    span_t0 = None
    if cache:
        sim, from_breakpoint, span_t0 = _start_from_cache(bundle, requested_t0)
    if sim is None:
        sim = _rebuild(manifest, root)
        span_t0 = _landed(sim.run_until(requested_t0), requested_t0, "span start")
    if span_t0 >= requested_t1:
        raise ValueError(
            f"The span start landed at {span_t0!r}, at or past the requested end {requested_t1!r}. "
            "Ask for a longer span."
        )

    if cache and span_t0 > 0 and not _has_breakpoint_at(bundle, requested_t0):
        save_breakpoint(sim, _breakpoint_dir(bundle) / _breakpoint_name(requested_t0))

    # Written into a fresh sibling temporary directory first, never into `out` directly. `out`
    # is only replaced, in one all-or-nothing step, after the fidelity compare below passes, so
    # a reader of `out` never sees a half-written bundle (an old manifest beside new, diverged
    # logs) and a diverged or otherwise failed attempt leaves `out` exactly as it was before.
    tmp = out.parent / f"{out.name}.tmp-{uuid.uuid4().hex}"
    scratch = plugin_dir or identity.code_root(identity.ROOT) / "workflow" / "analysis" / "experiments"
    committed = False
    try:
        store = JsonlStore(tmp / "logs", overwrite=True)
        sim.attach_telemetry(store, level)

        if probes:
            import srl.diagnosis.probes  # noqa: F401  (registers the promoted probes)
            from srl._discovery import import_plugin_files
            from srl.telemetry.probe import attach_probes, build_probe

            import_plugin_files(scratch / "probes", "analysis_scratch.probes")
            attach_probes(sim, [build_probe(name) for name in probes])

        span_t1 = _landed(sim.run_until(requested_t1), requested_t1, "span end")
        store.close()

        mine = list(store.iter("train"))
        theirs = {row["version"]: row for row in JsonlStore(bundle / "logs").iter("train")}
        try:
            _compare_train_rows(mine, theirs)
        except ZoomDivergence as err:
            raise ZoomDivergence(
                f"{err} from_breakpoint={str(from_breakpoint) if from_breakpoint is not None else None!r}."
            ) from err
        reader_outcome = _run_readers(sim, tmp, readers, scratch) if readers else None

        write_manifest(
            tmp,
            source="sim",
            level=level,
            config=manifest["config"],
            n_instances=len(sim.instances),
            span_s=span_t1 - span_t0,
            gated=None,
            zoom={
                "parent": str(bundle),
                "t0": span_t0,
                "t1": span_t1,
                "requested_t0": requested_t0,
                "requested_t1": requested_t1,
                "from_breakpoint": str(from_breakpoint) if from_breakpoint is not None else None,
            },
        )
        written_manifest = read_manifest(tmp)
        brief = build_brief(store, manifest=written_manifest)
        write_brief(tmp, brief)
        SimPlotter(store, tmp / "plots").plot_instance_load()

        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
        committed = True
    finally:
        if not committed:
            shutil.rmtree(tmp, ignore_errors=True)

    return {
        "bundle": str(out),
        "t0": span_t0,
        "t1": span_t1,
        "requested_t0": requested_t0,
        "requested_t1": requested_t1,
        "version": version,
        "fidelity": "ok",
        "level": level,
        "readers": reader_outcome,
        "from_breakpoint": str(from_breakpoint) if from_breakpoint is not None else None,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--t0", type=float, default=None)
    parser.add_argument("--t1", type=float, default=None)
    parser.add_argument("--probe", action="append", default=[], dest="probes")
    parser.add_argument("--level", choices=("standard", "full"), default="full")
    parser.add_argument("--reader", action="append", default=[], dest="readers")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    result = zoom(
        args.bundle,
        args.out,
        window=args.window,
        t0=args.t0,
        t1=args.t1,
        probes=tuple(args.probes),
        level=args.level,
        readers=tuple(args.readers),
    )
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
