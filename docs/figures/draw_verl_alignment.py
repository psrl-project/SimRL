"""
Render a real verl run against its SimRL simulation to SVG and PNG.

Reads `outputs/simulate/verl_aligned_drop_t2_v8b_realtrain`, a simulation whose
per-step training time is pinned to what the real run measured, and
`outputs/simulate/verl_aligned_drop_t2_v8b_real`, the real verl `separate_async`
run converted by `srl-verl-plot`. The `instance` streams are the
only telemetry both runs carry, so each curve sums the two rollout instances and
each band is one block of that run's `train` stream. The span and the busy-time
means come from `Series.from_store`, the summary `srl-compare` prints, and are
printed as well as drawn in the footer.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from canvas import (
    BG,
    BLUE,
    BOLD_LATIN,
    FONT_LATIN,
    GOLD,
    INK,
    LATIN,
    LINE,
    MUTED,
    OUT_DIRS,
    PALE_GOLD,
    REPO,
    TEAL,
    Canvas,
)
from matplotlib import font_manager, rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from srl.cli.compare import Series
from srl.telemetry.store import JsonlStore

NAME = "simrl-verl-alignment"
SIM_RUN = REPO / "outputs" / "simulate" / "verl_aligned_drop_t2_v8b_realtrain"
REAL_RUN = REPO / "outputs" / "simulate" / "verl_aligned_drop_t2_v8b_real"
PRODUCED_BY = {
    SIM_RUN: "bash examples/simulate/verl_aligned.sh",
    REAL_RUN: "srl-verl-plot <verl telemetry dir> --output-dir outputs/simulate/verl_aligned_drop_t2_v8b_real",
}
VERL_INSTANCES = (0, 1)

# Layout in authored pixels. The figure is 100 dpi, so 100 pixels make one inch.
W, H = 1280, 1208
AXES_X, AXES_W, AXES_H = 130, 1020, 290
PANEL_Y = (200, 615)
FOOTER_Y = 1010
# Kalam's line box is 1.59 em, so 18 pt footer lines need a 40 px pitch to keep their boxes apart.
FOOTER_SIZE, FOOTER_PITCH = 18, 40
# One sample per pixel column of the written PNG, finer than any feature of the curves.
FLEET_SAMPLES = AXES_W * Canvas.PNG_SCALE
BAND_FILL, BAND_EDGE = PALE_GOLD, GOLD

RC = {
    "font.family": LATIN["family"],
    "font.size": 20,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": LINE,
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "hatch.linewidth": 0.6,
    # Glyphs become paths so the SVG needs no font, and a fixed salt keeps its ids stable.
    "svg.fonttype": "path",
    "svg.hashsalt": NAME,
}


def register_fonts():
    """Register the vendored Kalam faces and check that matplotlib resolves to them."""
    for path in (FONT_LATIN, BOLD_LATIN):
        font_manager.fontManager.addfont(str(path))
    for weight, path in (("normal", FONT_LATIN), ("bold", BOLD_LATIN)):
        found = font_manager.findfont(
            font_manager.FontProperties(family=LATIN["family"], weight=weight), fallback_to_default=False
        )
        assert Path(found).name == path.name, f"Expected {path.name!r} for weight {weight!r}, got {found!r}."


def open_logs(run):
    """Open a run's logs read only. `JsonlStore` would create a missing directory instead of failing."""
    logs = run / "logs"
    if not logs.is_dir():
        raise SystemExit(f"No logs directory at {logs!s}. Produce it with: {PRODUCED_BY[run]}")
    return JsonlStore(logs)


def instance_series(store, instance_id):
    """Return `(t, running, waiting)` for one rollout instance."""
    rows = [(r["t"], r["num_running_reqs"], r["num_waiting_reqs"]) for r in store.iter(f"instance/{instance_id}")]
    assert rows, f"Instance {instance_id} has no rows under {store.root!s}."
    ts, running, waiting = (np.array(column, dtype=float) for column in zip(*rows))
    assert np.all(np.diff(ts) >= 0), f"Instance {instance_id} rows under {store.root!s} are not in time order."
    return ts, running, waiting


def at_times(grid, ts, values):
    """Return what `values` holds at each instant of `grid`, read as a step function."""
    return values[np.clip(np.searchsorted(ts, grid, side="right") - 1, 0, len(ts) - 1)]


def fleet_series(store, grid):
    """
    Return the requests the rollout side holds over `grid`, as `(running, waiting)`.

    Each instance logs on its own event times, so the fleet total is a sum of
    per-instance step functions read at shared instants.
    """
    running, waiting = np.zeros(len(grid)), np.zeros(len(grid))
    ended = np.zeros(len(grid), dtype=bool)
    for instance_id in VERL_INSTANCES:
        ts, run, wait = instance_series(store, instance_id)
        running += at_times(grid, ts, run)
        waiting += at_times(grid, ts, wait)
        ended |= grid > ts[-1]
    # Past a run's last row the step function stops rather than holding. Held
    # flat it would draw a tail out to the shared axis end, which reads as
    # requests the run never had.
    running[ended] = np.nan
    waiting[ended] = np.nan
    return running, waiting


def fleet_kv(store, grid):
    """Return the KV occupancy the rollout side is under, as the max over both instances.

    The two replicas do not saturate at the same instants, and preemption happens
    on the one that is fullest. A mean would report "neither is full" for a state
    where one is pegged and the other still has room.
    """
    out = np.zeros(len(grid))
    ended = np.zeros(len(grid), dtype=bool)
    for instance_id in VERL_INSTANCES:
        rows = list(store.iter(f"instance/{instance_id}"))
        ts = np.array([r["t"] for r in rows], dtype=float)
        kv = np.array([r.get("kv_cache_usage") or 0.0 for r in rows])
        out = np.maximum(out, at_times(grid, ts, kv))
        ended |= grid > ts[-1]
    out[ended] = np.nan
    return out


def train_windows(store):
    """
    Return every training block as `(start, recompute_end, train_end)`.

    The log-prob recompute opens a block and the gradient step follows it. The
    weight sync that closes the block is too short to draw, so a block ends
    where its gradient step ends.
    """
    return [
        (r["start"], r["start"] + r["recompute_time"], r["start"] + r["recompute_time"] + r["train_time"])
        for r in store.iter("train")
    ]


def draw_bands(ax, windows):
    """Shade the training blocks behind the curves, with the recompute head hatched."""
    for start, recompute_end, train_end in windows:
        ax.axvspan(start, train_end, color=BAND_FILL, linewidth=0, zorder=0)
        ax.axvspan(start, recompute_end, facecolor="none", edgecolor=BAND_EDGE, hatch="////", linewidth=0, zorder=0.5)
        for edge in (start, train_end):
            ax.axvline(edge, color=BAND_EDGE, linewidth=0.8, alpha=0.75, zorder=0.6)


def signed_percent(simulated, real):
    return f"{(simulated - real) / real * 100:+.1f}%"


def comparison_lines(sim, real):
    """Return the span and the two busy-time means, each against the real run."""
    return [
        f"span: SimRL {sim.span_s:.0f} s, real {real.span_s:.0f} s, {signed_percent(sim.span_s, real.span_s)}",
        f"busy-time mean in-flight requests: SimRL {sim.mean_running_busy:.1f}, "
        f"real {real.mean_running_busy:.1f}, {signed_percent(sim.mean_running_busy, real.mean_running_busy)}",
        f"busy-time mean KV occupancy: SimRL {sim.mean_kv_busy:.3f}, "
        f"real {real.mean_kv_busy:.3f}, {signed_percent(sim.mean_kv_busy, real.mean_kv_busy)}",
    ]


def fig_xy(x, y):
    """Convert authored pixels, measured from the top left, to figure coordinates."""
    return x / W, 1 - y / H


def axes_at(fig, x, y, w, h):
    ax = fig.add_axes([x / W, (H - y - h) / H, w / W, h / H])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LINE, linewidth=0.7, alpha=0.65)
    ax.tick_params(length=0, pad=7)
    ax.set_facecolor("none")
    return ax


def draw(stores, sim, real, footer):
    windows = {run: train_windows(store) for run, store in stores.items()}
    x_max = max(real.span_s, sim.span_s, *(end for rows in windows.values() for _, _, end in rows))
    grid = np.linspace(0, x_max, FLEET_SAMPLES)
    fleet = {run: fleet_series(store, grid) for run, store in stores.items()}
    kv = {run: fleet_kv(store, grid) for run, store in stores.items()}
    y_max = max(np.nanmax(running + waiting) for running, waiting in fleet.values())

    fig = Figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    fig.text(
        *fig_xy(60, 30),
        f"Qwen3-8B · H20 · training TP2/PP3/DP1 · rollout {real.n_instances}×TP1 · "
        f"batch 32 groups · {real.n_train_steps} training steps",
        fontsize=19, color=MUTED, va="top",
    )
    for (run, title, color), y in zip(((REAL_RUN, "real verl", BLUE), (SIM_RUN, "SimRL", TEAL)), PANEL_Y):
        ax = axes_at(fig, AXES_X, y, AXES_W, AXES_H)
        draw_bands(ax, windows[run])
        running, waiting = fleet[run]
        total = running + waiting
        # KV occupancy is the shaded field: it is a level, not a count, so it
        # reads as background under the request curve rather than as a second
        # series competing with it.
        kvax = ax.twinx()
        kvax.fill_between(grid, 0, kv[run], step="post", color=MUTED, alpha=0.20,
                          linewidth=0, zorder=1)
        kvax.set_ylim(0, 1.0)
        kvax.set_yticks([0, 0.5, 1.0])
        kvax.tick_params(length=0, pad=7, labelsize=18)
        kvax.set_ylabel("KV occupancy", fontsize=19, color=MUTED, labelpad=8)
        for spine in kvax.spines.values():
            spine.set_visible(False)
        ax.step(grid, total, where="post", color=color, linewidth=2.6, zorder=4)
        ax.set_xlim(0, x_max)
        ax.set_ylim(0, y_max * 1.07)
        ax.set_ylabel("rollout-side requests", fontsize=21)
        ax.set_title(title, loc="left", fontsize=24, fontweight="bold", color=color, pad=14)
    ax.set_xlabel("wall-clock time (s)", fontsize=21)

    # One legend in neutral ink serves both panels, because each title already names its color.
    legend = [
        (Line2D([], [], color=MUTED, linewidth=2.6), "rollout-side requests"),
        (Patch(facecolor=MUTED, alpha=0.20, linewidth=0), "KV occupancy (max of both)"),
        (Patch(facecolor=BAND_FILL, edgecolor=BAND_EDGE, linewidth=0.8, hatch="////"), "log-prob recompute"),
        (Patch(facecolor=BAND_FILL, edgecolor=BAND_EDGE, linewidth=0.8), "gradient step"),
    ]
    fig.legend(
        [handle for handle, _ in legend], [label for _, label in legend],
        loc="upper left", bbox_to_anchor=fig_xy(AXES_X - 10, 72), ncol=len(legend),
        frameon=False, fontsize=16, columnspacing=1.1, handlelength=1.8,
    )

    fig.add_artist(Line2D([60 / W, 1 - 60 / W], [1 - FOOTER_Y / H] * 2, color=LINE, linewidth=1.5))
    notes = [*footer, "Curve sums both instances; shaded field is the fuller one's KV occupancy; bands are training steps."]
    for i, line in enumerate(notes):
        fig.text(*fig_xy(60, FOOTER_Y + 14 + i * FOOTER_PITCH), line, fontsize=FOOTER_SIZE, color=MUTED, va="top")
    return fig


def build(out_dirs=None):
    stores = {run: open_logs(run) for run in (REAL_RUN, SIM_RUN)}
    real = Series.from_store(stores[REAL_RUN], "real")
    sim = Series.from_store(stores[SIM_RUN], "simulated")
    for summary in (real, sim):
        assert summary.n_instances == len(VERL_INSTANCES), (
            f"Expected {len(VERL_INSTANCES)} instance streams in the {summary.label} run, got {summary.n_instances}."
        )
    assert sim.n_train_steps == real.n_train_steps, (
        f"The runs train a different number of steps: simulated {sim.n_train_steps}, real {real.n_train_steps}."
    )
    footer = comparison_lines(sim, real)
    print("\n".join(footer))

    register_fonts()
    with rc_context(RC), warnings.catch_warnings():
        # A character Kalam has no glyph for would otherwise be drawn as a box.
        warnings.filterwarnings("error", message="Glyph .* missing from font")
        fig = draw(stores, sim, real, footer)
        for out_dir in out_dirs or OUT_DIRS:
            fig.savefig(out_dir / f"{NAME}.png", dpi=100 * Canvas.PNG_SCALE, facecolor=BG)
            fig.savefig(out_dir / f"{NAME}.svg", facecolor=BG, metadata={"Date": None})


if __name__ == "__main__":
    build()
