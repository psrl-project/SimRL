"""Plot the blog's Part III correctness figure: staleness composition per step.

One panel per eta in {0..5}. Each panel is a stacked bar per training step
(consume_version), colored by the staleness level each consumed trajectory
was generated at. The bar must always total BATCH_SIZE*GROUP_SIZE and never
carry a segment above the panel's own eta: that invariant is the point of the
experiment, not decoration, so panel titles and legends are kept minimal
(eta value only) to leave room for it to stay legible at 10 steps.

Usage:
    python plot_correctness_grid.py [--root DIR] [--out PATH.svg]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

from srl.diagnosis.staleness import consumed_by_step  # noqa: E402
from srl.telemetry.store import JsonlStore  # noqa: E402

_ETAS = (0, 1, 2, 3, 4, 5)
_CMAP = matplotlib.colormaps["Blues"]
_NORM = Normalize(vmin=-1.5, vmax=5)  # keeps staleness 0 visibly tinted, not white


def _staleness_color(level: int) -> tuple:
    return _CMAP(_NORM(level))


def plot_panel(ax, per_step: dict[int, dict[int, int]], eta: int, batch_height: int) -> None:
    steps = sorted(per_step.keys())
    max_observed = max((s for counts in per_step.values() for s in counts), default=0)
    levels = list(range(max_observed + 1))

    bottoms = [0.0] * len(steps)
    for level in levels:
        heights = [per_step[step].get(level, 0) for step in steps]
        ax.bar(
            steps,
            heights,
            width=0.9,
            bottom=bottoms,
            color=_staleness_color(level),
            edgecolor="none",
            label=f"staleness {level}",
        )
        bottoms = [b + h for b, h in zip(bottoms, heights)]

    ax.set_title(f"η = {eta}")
    ax.set_xlabel("training step (consume_version)")
    ax.set_ylabel("consumed trajectories")
    ax.set_ylim(0, batch_height * 1.08)
    ax.axhline(batch_height, color="black", linewidth=0.6, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, ncol=min(3, len(levels)), loc="lower right", framealpha=0.85)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "outputs/simulate/blog_part3/correctness",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "/apdcephfs_zwfy/share_303760348/lhy/blog_figures/blog_exp/correctness/staleness_composition_grid.svg"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-concurrency", type=int, default=40)
    parser.add_argument("--n-instances", type=int, default=2)
    parser.add_argument("--n-versions", type=int, default=10)
    args = parser.parse_args()

    batch_height = args.batch_size * args.group_size
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    all_ok = True
    for eta, ax in zip(_ETAS, axes.flat):
        per_step = consumed_by_step(JsonlStore(args.root / f"eta_{eta}" / "logs"))
        heights = {sum(counts.values()) for counts in per_step.values()}
        max_observed = max((s for counts in per_step.values() for s in counts), default=0)
        ok = heights == {batch_height} and max_observed <= eta
        all_ok = all_ok and ok
        plot_panel(ax, per_step, eta, batch_height)
        print(
            f"eta={eta}: steps={len(per_step)} heights={sorted(heights)} "
            f"max_observed_staleness={max_observed} bound={eta} ({'OK' if ok else 'MISMATCH'})"
        )

    fig.suptitle(
        "PSRL correctness: staleness composition per training step, η in {0..5}\n"
        f"max_concurrency={args.max_concurrency}/instance x {args.n_instances} instances = "
        f"{args.max_concurrency * args.n_instances} fleet-wide, N_VERSIONS={args.n_versions}"
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {args.out}")
    print(f"All eta points verified (height constant + max staleness <= eta): {all_ok}")


if __name__ == "__main__":
    main()
