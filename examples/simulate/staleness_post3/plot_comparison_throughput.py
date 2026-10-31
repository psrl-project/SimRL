"""Redesigned Part III comparison figure: grouped bars colored by system.

Single-axis bar chart, x = actual max staleness (1..3), five bars per bound
(one per system) sitting adjacent so the systems are directly comparable at
each bound. Color encodes system identity (fixed categorical order,
CVD-validated). Each bar's solid portion is consumed throughput; a hatched
muted-gray portion on top (same for every system -- gray carries no system
meaning, only hatch angle does) is aborted throughput, hatch angle keyed by
which layer aborted it (L2 mid-generation cancel, L3 pre-training staleness
drop). Horizontal gridlines for legibility; the discard-reason legend sits
inside the axes, upper-left, in its own framed box, separate from the
system legend above the figure.

Takes --root/--out/--n-versions so the same script draws the N_VERSIONS in
{5, 10, 20} variants side by side (`comparison_b16_v5`, `comparison_b16_v10`,
`comparison_b16` respectively) -- shorter runs leave less time for a system's
own admission/discard dynamics to play out, which is the point of comparing
them, not an inconsistency between the three figures.

Data is pre-aligned at generation time, not in this script: each system's own
run directory `p{b}` already stores the point whose *actually achieved* max
staleness equals `b`, not the point whose raw knob equals `b`. Two systems
need their raw knob shifted to land there, because their own convention does
not read staleness off the knob 1:1:

- verl (drop): `OffPolicySpan`'s span formula is `v_train - admit_version + 1`,
  so `max_off_policy_threshold=t` only tolerates a version gap of `t - 1`.
  `p{b}` was generated with `max_off_policy_threshold=b+1`, `num_warmup_batches=1`
  (the real default, left untouched).
- NeMo-RL (in_order): stamps each cohort with its own target training step,
  so a group taken at `max_lookahead_versions=L` carries staleness `L - 1`,
  always one step under its own knob. `p{b}` was generated with
  `max_lookahead_versions=b+1`.

Ours (psrl), verl, and NeMo-RL can all plateau below the top of `_BOUNDS` on
a short enough run (too few training versions for that much staleness to
develop on this trace, independent of how loose the knob is set) -- when
that happens the higher-bound run directory is a copy of the one it
plateaued at, and the chart draws two identical bars rather than hiding the
plateau. ROLL and TRL need no shift and reach actual staleness 1-3 natively.

Usage:
    python plot_comparison_throughput.py --root .../comparison_b16_v10 \\
        --out .../throughput_v10.svg
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from srl.diagnosis.staleness import check_same_consumption, staleness_breakdown  # noqa: E402
from srl.telemetry.store import JsonlStore  # noqa: E402
from srl.visualizer.plots import _FIG_DPI  # noqa: E402
from srl.visualizer.staleness_sweep import _RC_OVERRIDES  # noqa: E402

_SERIES = {
    "Ours": "psrl/p{b}",
    "NeMo-RL (in_order)": "nemo_rl_in_order/p{b}",
    "verl (drop)": "verl_v1/p{b}",
    "TRL": "trl/p{b}",
    "ROLL": "roll/p{b}",
}
# Fixed categorical order, dataviz-skill validated palette (blue/orange/aqua/magenta/yellow).
_COLORS = {
    "Ours": "#2a78d6",
    "NeMo-RL (in_order)": "#eb6834",
    "verl (drop)": "#1baf7a",
    "TRL": "#e87ba4",
    "ROLL": "#eda100",
}
# Chart-chrome tokens from the dataviz skill's reference palette.
_MUTED = "#c3c2b7"  # "Baseline / axis" -- lighter than "Muted", less heavy as a fill
_SECONDARY_INK = "#52514e"  # "Secondary ink" -- kept darker, for edge/hatch definition
_GRIDLINE = "#e1e0d9"  # "Gridline (hairline)"
_REASON_LABEL = {"l2_cancel": "L2", "l3_stale": "L3"}
_HATCH_BY_REASON = {"l2_cancel": "////", "l3_stale": "xxxx"}


def _load(root: Path, bounds: list[int]):
    return {
        label: {bound: staleness_breakdown(JsonlStore(root / template.format(b=bound) / "logs")) for bound in bounds}
        for label, template in _SERIES.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-versions", type=int, default=None, help="Only used in the subtitle.")
    parser.add_argument("--max-bound", type=int, default=3)
    parser.add_argument("--preview", type=Path, default=Path("/tmp/comparison_preview.png"))
    args = parser.parse_args()

    bounds = list(range(1, args.max_bound + 1))
    data = _load(args.root, bounds)
    every_point = [(str(b), points[b]) for points in data.values() for b in bounds]
    check_same_consumption(every_point)

    n_systems = len(_SERIES)
    group_width = 0.8
    bar_width = group_width / n_systems
    x = np.arange(len(bounds))

    with plt.rc_context(_RC_OVERRIDES):
        fig, ax = plt.subplots(figsize=(13.0, 6.2))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=_GRIDLINE, linewidth=0.9, zorder=0)
        ax.grid(axis="x", visible=False)

        legend_handles = []
        reasons_seen: list[str] = []
        offsets: dict[str, float] = {}
        totals: dict[str, dict[int, float]] = {}  # raw (total bar) throughput per label, keyed by bound
        for i, (label, points) in enumerate(data.items()):
            color = _COLORS[label]
            offset = (i - (n_systems - 1) / 2) * bar_width
            offsets[label] = offset
            consumed = np.array([points[b].total_consumed_tokens / points[b].span for b in bounds])
            xs = x + offset
            bars = ax.bar(
                xs,
                consumed,
                bar_width * 0.92,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                label=label,
                zorder=3,
            )
            legend_handles.append(bars)

            bottom = consumed.copy()
            label_totals: dict[int, float] = {}
            for local_i, bound in enumerate(bounds):
                bd = points[bound]
                for reason, n in sorted(bd.wasted_tokens.items()):
                    if not n:
                        continue
                    if reason not in reasons_seen:
                        reasons_seen.append(reason)
                    height = n / bd.span
                    ax.bar(
                        xs[local_i],
                        height,
                        bar_width * 0.92,
                        bottom=bottom[local_i],
                        color=_MUTED,
                        edgecolor=_SECONDARY_INK,
                        linewidth=0.6,
                        hatch=_HATCH_BY_REASON[reason],
                        zorder=3,
                    )
                    bottom[local_i] += height
                label_totals[bound] = bottom[local_i]
            totals[label] = label_totals

        # Direct labels on every bar: CONSUMED (effective, post-discard)
        # throughput -- not the raw total including the gray aborted
        # segment -- and, for every system but Ours, a second line below it
        # with the speedup Ours has over that bar at the same bound, on the
        # same consumed-throughput basis as the printed value. Positioned at
        # the top of the whole bar (including any gray segment), with a
        # light background box so it stays legible over the gray hatching.
        tallest = max(v for label_totals in totals.values() for v in label_totals.values())
        label_gap = tallest * 0.018
        consumed_by_label = {
            label: {b: points[b].total_consumed_tokens / points[b].span for b in bounds}
            for label, points in data.items()
        }
        label_bbox = dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0)
        for label in data:
            offset = offsets[label]
            for bound in bounds:
                value = consumed_by_label[label][bound]  # the number shown
                y_pos = totals[label][bound]  # positioned at the top of the WHOLE bar, including any gray segment
                x_pos = bounds.index(bound) + offset
                if label == "Ours":
                    ax.text(
                        x_pos, y_pos + label_gap, f"{value:.0f}",
                        ha="center", va="bottom", fontsize=8.5, color=_SECONDARY_INK, zorder=4, bbox=label_bbox,
                    )
                else:
                    ours_value = consumed_by_label["Ours"][bound]
                    ratio = ours_value / value
                    ax.text(
                        x_pos, y_pos + label_gap, f"{value:.0f}\n({ratio:.2f}×)",
                        ha="center", va="bottom", fontsize=8.5, color=_SECONDARY_INK, zorder=4, linespacing=1.4,
                        bbox=label_bbox,
                    )

        ax.set_ylim(0, tallest * 1.22)
        ax.set_xticks(x)
        ax.set_xticklabels([str(b) for b in bounds])
        ax.set_xlabel("max staleness")
        ax.set_ylabel("Throughput [tokens / s]")
        ax.set_xlim(-0.5, len(bounds) - 0.5)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        # Top: system legend, one row, outside the axes.
        fig.legend(
            legend_handles,
            list(_SERIES.keys()),
            loc="upper center",
            bbox_to_anchor=(0.5, 1.04),
            ncol=n_systems,
            frameon=False,
            fontsize=13,
        )

        # Aborted (L2)/(L3) reason legend: inside the axes, upper-left, framed.
        reason_handles = [
            Patch(
                facecolor=_MUTED,
                edgecolor=_SECONDARY_INK,
                hatch=_HATCH_BY_REASON[r],
                label=f"Aborted ({_REASON_LABEL[r]})",
                linewidth=0.6,
            )
            for r in sorted(reasons_seen)
        ]
        if reason_handles:
            inset_legend = ax.legend(
                handles=reason_handles,
                loc="upper left",
                ncol=len(reason_handles),
                frameon=True,
                fancybox=False,
                edgecolor=_GRIDLINE,
                facecolor="white",
                framealpha=0.95,
                fontsize=11,
                borderpad=0.7,
            )
            inset_legend.set_zorder(5)

        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=_FIG_DPI, bbox_inches="tight")
        fig.savefig(args.preview, dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"Wrote {args.out}")
    print(f"Preview {args.preview}")


if __name__ == "__main__":
    main()
