"""Turn a replayed run into a diagnosis: numbers, figures, and a report.

Runs in the same process as the replay so it can price bounds with the very
cost models the engine used, rather than rebuilding an approximation of them.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from srl._discovery import import_plugin_files
from srl.diagnosis.fleet import idle_windows, instance_imbalance
from srl.diagnosis.readers import (
    DEFAULT_READERS,
    MissingTelemetry,
    ReaderContext,
    build_context,
    run_readers,
)
from srl.telemetry.store import JsonlStore
from srl.visualizer.diagnosis import DiagnosisPlotter

_SHARED = str(Path(__file__).resolve().parents[2] / "_shared" / "scripts")
if _SHARED not in sys.path:
    sys.path.insert(0, _SHARED)

from workspace import identity  # noqa: E402

SCRATCH = identity.code_root(identity.ROOT) / "workflow" / "analysis" / "experiments"
"""Where the analysis agent's scratch readers and figures live, in `readers/` and `figures/`."""


def load_scratch(plugin_dir: Path | None = None) -> None:
    """Import the scratch readers and figures so they register. Safe to call more than once."""
    base = plugin_dir or SCRATCH
    import_plugin_files(base / "readers", "analysis_scratch.readers")
    import_plugin_files(base / "figures", "analysis_scratch.figures")


def context(sim, trace_dir: Path) -> ReaderContext:
    """
    Reconstruct a replayed run once, for every reader to read.

    Args:
        sim: The finished `Simulator`, still holding its cost models.
        trace_dir (Path): Directory holding the replay's telemetry streams.

    Returns:
        ReaderContext: The reconstruction and what is derived from it.

    Raises:
        CrossSourceCheckError: When a cross-source check fails, since every downstream
            number would then be built on a reconstruction known to disagree with the streams.
    """
    return build_context(
        JsonlStore(trace_dir),
        rollout_cost=sim.rollout_cost,
        tp_by_instance={inst.instance_id: inst.tp for inst in sim.instances},
        block_size=sim.cfg.block_size,
        staleness_horizon=sim.cfg.staleness_horizon or 0,
        cfg=sim.cfg,
    )


def assemble(
    ctx: ReaderContext, readers: Sequence[str] | None = None, plugin_dir: Path | None = None
) -> dict[str, Any]:
    """
    Run readers on a context and merge their sections into one diagnosis.

    Args:
        ctx (ReaderContext): The reconstruction to read.
        readers (Sequence[str] | None): Registered reader names to run, in order.
            None runs `DEFAULT_READERS`, which reproduce the fixed pipeline this script had before
            readers existed.
        plugin_dir (Path | None): Where scratch plugins live. None means `workflow/analysis/experiments/`
            under the code root, a workspace.

    Returns:
        dict: Every reader's sections, the cross-source checks, and a `readers` record of which
            ran and which were skipped with the reason.
    """
    load_scratch(plugin_dir)
    run = run_readers(ctx, DEFAULT_READERS if readers is None else readers)
    reconstruction_checks = ctx.checks if ctx.reconstructed else []
    return {
        "checks": [dataclasses.asdict(check) for check in [*reconstruction_checks, *run.checks]],
        **run.sections,
        "readers": {"ran": run.ran, "skipped": run.skipped},
    }


def build(
    sim, trace_dir: Path, readers: Sequence[str] | None = None, plugin_dir: Path | None = None
) -> dict[str, Any]:
    """
    Compute the whole diagnosis for one replayed run.

    Args:
        sim: The finished `Simulator`, still holding its cost models.
        trace_dir (Path): Directory holding the replay's telemetry streams.
        readers (Sequence[str] | None): Registered reader names to run. None runs the defaults.
        plugin_dir (Path | None): Where scratch plugins live. None means `workflow/analysis/experiments/`
            under the code root, a workspace.

    Returns:
        dict: See `assemble`.
    """
    return assemble(context(sim, trace_dir), readers, plugin_dir)


def write(
    sim,
    trace_dir: Path,
    out_dir: Path,
    row: dict[str, Any],
    reason: str,
    readers: Sequence[str] | None = None,
    figures: Sequence[str] | None = None,
    plugin_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Write `diagnosis.json` and the figures for one row, returning the diagnosis.

    Args:
        sim: The finished `Simulator`.
        trace_dir (Path): Replay telemetry directory.
        out_dir (Path): Where `diagnosis.json` and `figures/` go.
        row (dict): The original summary row.
        reason (str): Why this row was selected.
        readers (Sequence[str] | None): Registered reader names to run. None runs the defaults.
        figures (Sequence[str] | None): Registered figure names to draw. None draws every figure
            that is not high cost, which leaves out the per-phase gantt that does not finish on a
            run where requests stay resident for a long time. Name it to draw it anyway.
        plugin_dir (Path | None): Where scratch plugins live. None means `workflow/analysis/experiments/`
            under the code root, a workspace.

    Returns:
        dict: The diagnosis, with the row and reason attached.
    """
    ctx = context(sim, trace_dir)
    diagnosis = assemble(ctx, readers, plugin_dir)
    diagnosis["row_id"] = row["row_id"]
    diagnosis["selected_because"] = reason
    diagnosis["row"] = row
    out_dir.mkdir(parents=True, exist_ok=True)

    # The standard figures draw the reconstruction, so a run it cannot describe gets none of them.
    try:
        plotter = DiagnosisPlotter(
            store=ctx.store,
            timelines=ctx.timelines,
            steps_=ctx.steps_,
            windows=idle_windows(ctx.store, ctx.steps_, ctx.timelines, ctx.staleness_horizon),
            imbalance=instance_imbalance(ctx.store),
            out_dir=out_dir / "figures",
        )
    except MissingTelemetry as error:
        diagnosis["figures_skipped"] = str(error)
    else:
        plotter.plot(figures)
    (out_dir / "diagnosis.json").write_text(json.dumps(diagnosis, indent=1, default=str))
    return diagnosis
