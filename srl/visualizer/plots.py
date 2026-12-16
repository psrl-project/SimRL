"""Offline matplotlib visualization, driven entirely by a `JsonlStore`.

`SimPlotter` never touches `SimResult` or holds simulation history itself:
every plot streams the records it needs straight out of the store's JSONL
files. This means visualization can run standalone against a previous run's
logs (see `srl.cli.plot`) without re-simulating, and adding a new plot is
just a new `plot_*` method plus `store.iter("some_stream")`: no changes to
the simulator or the store are required.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from ..telemetry.offline import instance_offline_spans, offline_windows, training_windows  # noqa: E402
from ..telemetry.store import JsonlStore  # noqa: E402

_INSTANCE_PREFIX = "instance/"

# Categorical hues (blue/orange/aqua) and the blue sequential ramp, from the
# dataviz skill's validated palette -- CVD-checked with
# scripts/validate_palette.js rather than hand-picked. Blue marks
# system/infrastructure state (training phases, KV occupancy); orange marks
# queued request volume; aqua marks in-flight request volume. The aqua slot's
# contrast-vs-surface WARN is relieved by the legend every panel already
# carries (a visible direct label), per the skill's mitigation rule.
_BLUE = "#2a78d6"
_BLUE_LIGHT = "#6da7ec"
_BLUE_DARK = "#104281"
_SWITCH = "#8c8c8c"
_ORANGE = "#eb6834"
_AQUA = "#1baf7a"
# A neutral background highlight, not a data color, so it stays outside the
# categorical palette and is shared verbatim by every plot that shades the
# training window.
_TRAIN_WINDOW_SHADE = "navajowhite"

_FIG_DPI = 300


def load_layout(has_gateway: bool, has_agent: bool, n_instances: int) -> list[float]:
    """Height ratios of the `instance_load` subplots, top to bottom."""
    return [*([0.5] if has_gateway else []), *([0.5] if has_agent else []), 0.35, *([1] * n_instances)]

plt.rcParams.update(
    {
        "font.size": 13,
        "axes.titlesize": 15,
        "axes.labelsize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.titlesize": 18,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c3c2b7",
        "axes.grid": True,
        "grid.color": "#e1e0d9",
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "lines.linewidth": 2.0,
    }
)

# The training block, in the order the phases actually run. `Simulator._start_training`
# only sums the durations and never orders them, so the order here is the one a real
# PSRL run exhibits: log-prob recomputation, then the optimizer step, then the weight push.
# A colocated step also hands the GPUs over on both ends, which its `transition` rows record.
_TRAIN_PHASES = (
    ("rollout_to_train_time", "switch", _SWITCH),
    ("recompute_time", "recompute", _BLUE_LIGHT),
    ("train_time", "train", _BLUE),
    ("sync_time", "sync", _BLUE_DARK),
    ("train_to_rollout_time", "switch", _SWITCH),
)

# Applied only when a fleet is heterogeneous. Darker with higher degree, so the
# figure reads as a shape without checking the text.
_TP_COLOURS = {
    1: "#1f77b4",
    2: "#d62728",
    4: "#7f2704",
    8: "#3f007d",
}


class SimPlotter:
    """Generates offline plots by reading a `JsonlStore`'s log streams.

    Args:
        store: The store holding the run's telemetry streams.
        output_dir: Directory the PNGs are written to.
        time_label: X-axis label. The default suits a simulation. A store
            converted from a real run should say so, since its axis is
            measured wall-clock rather than simulated time.
    """

    def __init__(
        self,
        store: JsonlStore,
        output_dir: str | Path = "outputs/plots",
        time_label: str = "Simulation Time (s)",
    ):
        self.store = store
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.time_label = time_label

    def _instance_ids(self) -> list[int]:
        ids = []
        for name in self.store.list_streams():
            if not name.startswith(_INSTANCE_PREFIX):
                continue
            try:
                ids.append(int(name[len(_INSTANCE_PREFIX) :]))
            except ValueError:
                continue
        return sorted(set(ids))

    def _train_intervals(self) -> list[tuple[float, float]]:
        rows = list(self.store.iter("train"))
        rows.sort(key=lambda r: r["start"])
        return [(r["start"], r["end"]) for r in rows]

    def _train_start_events(self) -> list[tuple[float, int]]:
        """Return `(start_time, published_version)` for each training step."""
        rows = list(self.store.iter("train"))
        rows.sort(key=lambda r: r["start"])
        return [
            (float(row["start"]), int(row.get("version", index + 1)))
            for index, row in enumerate(rows)
        ]

    def _train_phase_spans(self) -> list[list[tuple[float, float, str, str]]]:
        """Split each training block into its `(start, end, label, colour)` phases.

        A phase with zero duration yields no span, which is what keeps an
        unmodelled cost visible as an absence rather than silently widening its
        neighbours. Any time in the block not accounted for by the named
        phases is attributed to `train`, so the drawn band always covers the
        whole block.
        """
        rows = list(self.store.iter("train"))
        rows.sort(key=lambda r: r["start"])

        switches = {w.version: w for w in training_windows(self.store)}
        blocks = []
        for row in rows:
            durations = {key: float(row.get(key, 0.0) or 0.0) for key, _, _ in _TRAIN_PHASES}
            window = switches.get(row.get("version"))
            start, end = row["start"], row["end"]
            if window is not None:
                durations["rollout_to_train_time"] = window.rollout_to_train_s
                durations["train_to_rollout_time"] = window.train_to_rollout_s
                # The train row covers training alone. The block covers the handovers too.
                start, end = window.take, window.rollout_ready
            unattributed = (end - start) - sum(durations.values())
            durations["train_time"] += unattributed

            spans, cursor = [], start
            for key, label, colour in _TRAIN_PHASES:
                width = durations[key]
                if width <= 0.0:
                    continue
                spans.append((cursor, cursor + width, label, colour))
                cursor += width
            blocks.append(spans)
        return blocks

    def _offline_cover_spans(
        self,
        instance_id: int,
        phase_blocks: list[list[tuple[float, float, str, str]]],
    ) -> list[tuple[float, float, str]]:
        """`(start, end, colour)` to paint over this instance's row inside its offline spans.

        Only the instances training actually took are covered, so a hybrid run leaves the
        instances that kept serving reading as the busy rows they were.
        """
        offline = instance_offline_spans(self.store, instance_id)
        if not offline:
            return []
        return [
            (start, end, colour)
            for spans in phase_blocks
            for start, end, _, colour in spans
            if any(start < offline_end and offline_start < end for offline_start, offline_end in offline)
        ]

    def _gateway_rows(self) -> list[dict]:
        return list(self.store.iter("gateway"))

    def _agent_rows(self) -> list[dict]:
        return sorted(self.store.iter("agent"), key=lambda r: r["t"])

    def _reshape_times(self) -> list[float]:
        """Commit times of every dynamic-parallel fleet reshape, or `[]` when the run never
        configured one (`transition` rows with no reshape reason)."""
        return [r["t"] for r in self.store.iter("transition") if r.get("reason") == "reshape"]

    def _consume_rows(self) -> list[dict]:
        return [r for r in self.store.iter("request") if r.get("event") == "consume"]

    def _empty_placeholder(self, path: Path, title: str) -> Path:
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.text(0.5, 0.5, title, ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        fig.savefig(path, dpi=_FIG_DPI)
        plt.close(fig)
        return path

    def plot_instance_load(self) -> Path:
        """Train phase band on top, one running/total/KV subplot per instance below.

        The same figure serves a simulation and a real PSRL run: both write the
        `instance/*` and `train` streams this reads, so there is one drawing
        implementation rather than two that drift apart. A real run additionally
        writes `gateway`, which adds a router queue-depth row above the band.
        A run with agentic turns, simulated or converted from a real one, also
        writes `agent`, which adds a row of its own between the gateway row and
        the band; its held-by-scheduler line is drawn only when the source
        knows that count.
        """
        path = self.output_dir / "instance_load.png"
        instance_ids = self._instance_ids()
        if not instance_ids:
            return self._empty_placeholder(path, "No instance telemetry logged")

        intervals = self._train_intervals()
        phase_blocks = self._train_phase_spans()
        gateway_rows = self._gateway_rows()
        agent_rows = self._agent_rows()
        reshape_times = self._reshape_times()
        any_offline = bool(offline_windows(self.store))

        n = len(instance_ids)
        heights = load_layout(bool(gateway_rows), bool(agent_rows), n)
        extra_rows = (1 if gateway_rows else 0) + (1 if agent_rows else 0)
        fig, axes = plt.subplots(
            len(heights),
            1,
            figsize=(10, 2 + 2.6 * n + 1.2 * extra_rows),
            sharex=True,
            gridspec_kw={"height_ratios": heights},
        )
        axes = list(axes)
        gateway_ax = axes.pop(0) if gateway_rows else None
        agent_ax = axes.pop(0) if agent_rows else None
        train_ax = axes[0]
        inst_axes = axes[1:]

        # Light shading spans the whole block on every row, so the training
        # block still reads as one region on the subplots below even though the
        # band itself is split into phases.
        shaded_axes = [
            *([gateway_ax] if gateway_ax is not None else []),
            *([agent_ax] if agent_ax is not None else []),
            *axes,
        ]
        for ax in shaded_axes:
            for start, end in intervals:
                ax.axvspan(start, end, color=_TRAIN_WINDOW_SHADE, alpha=0.35, zorder=0)
            # A reshape is a point event, not a span: a solid shade would read as "the fleet
            # was reshaping for this whole interval," which it is not -- only the instant marks.
            for t in reshape_times:
                ax.axvline(t, color="darkgreen", linestyle="--", linewidth=1.0, alpha=0.7, zorder=3)

        if gateway_ax is not None:
            ts = [r["t"] for r in gateway_rows]
            queue = [r["queue_len"] for r in gateway_rows]
            gateway_ax.step(ts, queue, where="post", color=_ORANGE, zorder=2)
            gateway_ax.fill_between(ts, queue, step="post", color=_ORANGE, alpha=0.25, zorder=1)
            gateway_ax.set_ylabel("router\nqueue")

        if agent_ax is not None:
            ts = [r["t"] for r in agent_rows]
            agent_ax.step(ts, [r["n_in_tool"] for r in agent_rows], where="post", color=_AQUA, label="in tool call")
            if any(r["n_held"] is not None for r in agent_rows):
                agent_ax.step(
                    ts, [r["n_held"] or 0 for r in agent_rows], where="post", color=_ORANGE,
                    label="held by scheduler",
                )
            agent_ax.set_ylabel("agent\nproxy")
            agent_ax.legend(loc="upper left")

        drawn_phases: dict[str, str] = {}
        for spans in phase_blocks:
            for start, end, label, colour in spans:
                train_ax.axvspan(start, end, color=colour, alpha=0.9, zorder=1)
                drawn_phases[label] = colour
        train_ax.set_yticks([])
        train_ax.set_ylabel("train")

        # The phase key goes on the figure rather than inside the band, whose
        # full width is occupied by the blocks it would otherwise cover.
        fig.suptitle("Instance Load, colocated" if any_offline else "Instance Load")
        if drawn_phases:
            fig.legend(
                handles=[Patch(facecolor=c, label=name) for name, c in drawn_phases.items()],
                loc="upper right",
                bbox_to_anchor=(0.99, 0.995),
                ncol=len(drawn_phases),
                frameon=False,
            )

        # Two identical occupancy curves mean different things if one instance
        # holds twice the GPUs.
        tp_by_instance = self._tp_by_instance(instance_ids)
        distinct_tp = {tp for tp in tp_by_instance.values() if tp is not None}
        heterogeneous = len(distinct_tp) > 1

        for ax, iid in zip(inst_axes, instance_ids):
            rows = list(self.store.iter(f"instance/{iid}"))
            if rows:
                offline_covers = self._offline_cover_spans(iid, phase_blocks)
                ts = [r["t"] for r in rows]
                running = [r["num_running_reqs"] for r in rows]
                total = [r["num_running_reqs"] + r["num_waiting_reqs"] for r in rows]
                kv = [r.get("kv_cache_usage", 0.0) for r in rows]

                ax.step(ts, total, where="post", color=_ORANGE, label="request_num", zorder=2)
                ax.step(ts, running, where="post", color=_AQUA, label="running_request_num", zorder=2)
                ax.set_ylabel("# requests")

                # KV is interpolated, not stepped: a committed decode segment
                # covers many steps with no event in between, and every running
                # request gains one token per step, so occupancy climbs linearly
                # across the gap. Stepping it would hold the segment's opening
                # value flat and understate KV for the whole segment. Genuine
                # discontinuities (abort on weight update) are logged as two
                # samples at the same `t`, so they still render vertical.
                kv_ax = ax.twinx()
                kv_ax.fill_between(ts, kv, color=_BLUE, alpha=0.3, zorder=1)
                kv_ax.set_ylim(0, 1)
                kv_ax.set_ylabel("KV util", color=_BLUE)
                # Tinted to match its own fill, since a second y-axis is only
                # self-explanatory if its scale visibly belongs to one series.
                kv_ax.spines["right"].set_visible(True)
                kv_ax.spines["right"].set_color(_BLUE)
                kv_ax.tick_params(axis="y", colors=_BLUE)
                # On the twin axis, which draws above both the request lines and the KV fill.
                for start, end, colour in offline_covers:
                    kv_ax.axvspan(start, end, color=colour, alpha=1.0, zorder=5)
                # The cover lives on the twin axis, which matplotlib renders after
                # the primary one, so a legend on the primary axis is painted over.
                # Move it to the twin axis with the primary axis's handles.
                if offline_covers:
                    handles, labels = ax.get_legend_handles_labels()
                    # The cover is a patch on this axis, not a plotted line, so it needs its
                    # own legend entry rather than picking one up from the request curves.
                    handles.append(Patch(facecolor=_TRAIN_WINDOW_SHADE))
                    labels.append("GPU held by training")
                    legend = kv_ax.legend(handles, labels, loc="upper left")
                    legend.set_zorder(6)
                else:
                    ax.legend(loc="upper left")
            tp = tp_by_instance.get(iid)
            if tp is None:
                ax.set_title(f"instance {iid}")
            else:
                # Coloured only when heterogeneous, so the homogeneous case does
                # not look busier than it is.
                ax.set_title(
                    f"instance {iid}: TP{tp} ({tp} GPU{'s' if tp > 1 else ''})",
                    color=_TP_COLOURS.get(tp, "black") if heterogeneous else "black",
                    fontweight="bold" if heterogeneous else "normal",
                )

        if heterogeneous:
            # The per-row titles say what each instance is. This says how the
            # GPUs were split overall.
            shape = "  ".join(
                f"{sum(1 for v in tp_by_instance.values() if v == tp)}xTP{tp}"
                for tp in sorted(distinct_tp)
            )
            total_gpus = sum(tp for tp in tp_by_instance.values() if tp is not None)
            fig.suptitle(
                f"Instance Load, heterogeneous fleet: {shape} ({total_gpus} GPUs)"
            )

        inst_axes[-1].set_xlabel(self.time_label)
        fig.tight_layout()
        fig.savefig(path, dpi=_FIG_DPI)
        plt.close(fig)
        return path

    def _tp_by_instance(self, instance_ids: Sequence[int]) -> dict[int, int | None]:
        """Return each instance's tensor-parallel degree, or None when unlogged.

        Reads the first sample of each stream: the degree is written on every
        sample so a re-shaped fleet is representable, but the opening value is
        what labels the row. None rather than a default of 1, so a run recorded
        before the field existed is drawn without a degree instead of being
        labelled with a wrong one.
        """
        degrees: dict[int, int | None] = {}
        for iid in instance_ids:
            degrees[iid] = None
            for row in self.store.iter(f"instance/{iid}"):
                tp = row.get("tp")
                if tp is not None:
                    degrees[iid] = int(tp)
                break
        return degrees

    def plot_rollout_step(self) -> Path:
        """Per-instance scatter of engine step wall-clock cost: prefill dt vs. decode dt."""
        path = self.output_dir / "rollout_step.png"
        rows = list(self.store.iter("rollout_step"))
        instance_ids = self._instance_ids()
        if not rows or not instance_ids:
            return self._empty_placeholder(path, "No rollout_step telemetry logged")

        intervals = self._train_intervals()
        by_instance: dict[int, list[dict]] = defaultdict(list)
        for r in rows:
            by_instance[r["instance_id"]].append(r)

        n = len(instance_ids)
        fig, axes = plt.subplots(n, 1, figsize=(12, 2.6 * n), sharex=True)
        if n == 1:
            axes = [axes]

        for ax, iid in zip(axes, instance_ids):
            for start, end in intervals:
                ax.axvspan(start, end, color=_TRAIN_WINDOW_SHADE, alpha=0.35, zorder=0)
            inst_rows = by_instance.get(iid, [])
            mixed = [r for r in inst_rows if r["phase"] == "mixed"]
            decode = [r for r in inst_rows if r["phase"] == "decode"]

            ax.scatter(
                [r["t"] for r in mixed], [r["dt"] for r in mixed],
                s=8, alpha=0.6, color="crimson", label="engine step dt", zorder=2,
            )
            ax.scatter(
                [r["t"] for r in decode], [r["dt"] for r in decode],
                s=8, alpha=0.6, color="steelblue", label="decode segment dt", zorder=2,
            )
            ax.set_ylabel("step dt (s)")
            ax.set_title(f"instance {iid}")
            ax.legend(loc="upper left")

        axes[-1].set_xlabel(self.time_label)
        fig.tight_layout()
        fig.savefig(path, dpi=_FIG_DPI)
        plt.close(fig)
        return path

    def plot_staleness_distribution(self) -> Path:
        """Grouped integer bars: true vs reported staleness of consumed requests.

        True = consume_version - v_min (oldest weight that produced any token).
        Reported = consume_version - v_max (newest weight that produced any token).
        They differ only when a request's tokens span multiple weight versions
        (partial rollout that actually kept generating after an abort).
        """
        path = self.output_dir / "staleness_distribution.png"
        consume_rows = self._consume_rows()
        if not consume_rows:
            return self._empty_placeholder(path, "No consumed requests logged")

        true_vals = [
            r["staleness_true"] if r.get("staleness_true") is not None else r["consume_version"] - r["v_min"]
            for r in consume_rows
        ]
        reported_vals = [
            r["staleness_reported"]
            if r.get("staleness_reported") is not None
            else r["consume_version"] - r["v_max"]
            for r in consume_rows
        ]

        lo = min(min(true_vals), min(reported_vals))
        hi = max(max(true_vals), max(reported_vals))
        xs = list(range(lo, hi + 1))
        true_counts = [true_vals.count(x) for x in xs]
        reported_counts = [reported_vals.count(x) for x in xs]

        fig, ax = plt.subplots(figsize=(8, 5))
        width = 0.35
        ax.bar([x - width / 2 for x in xs], true_counts, width, color="coral", label="True = consume_v − v_min")
        ax.bar(
            [x + width / 2 for x in xs],
            reported_counts,
            width,
            color="steelblue",
            label="Reported = consume_v − v_max",
        )
        ax.set_xticks(xs)
        ax.set_xlabel("Staleness (integer versions)")
        ax.set_ylabel("Count")
        ax.set_title("Staleness of consumed requests")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=_FIG_DPI)
        plt.close(fig)
        return path

    def plot_request_timeline(self) -> Path:
        path = self.output_dir / "request_timeline.png"
        consume_rows = self._consume_rows()
        if not consume_rows:
            return self._empty_placeholder(path, "No consumed requests logged")

        fig, ax = plt.subplots(figsize=(12, 6))
        admit_times = [r["admit_time"] for r in consume_rows]
        complete_times = [
            r["complete_time"] if r["complete_time"] is not None else r["admit_time"] for r in consume_rows
        ]
        durations = [c - a for a, c in zip(admit_times, complete_times)]
        lengths = [r["generated"] for r in consume_rows]

        sc = ax.scatter(admit_times, durations, c=lengths, s=10, alpha=0.6, cmap="viridis")
        ax.set_xlabel("Admission Time (s)")
        ax.set_ylabel("Generation Duration (s)")
        ax.set_title("Request Durations (color = output length)")
        fig.colorbar(sc, ax=ax, label="Output Tokens")
        fig.tight_layout()
        fig.savefig(path, dpi=_FIG_DPI)
        plt.close(fig)
        return path

    def plot_throughput(self, window_size: float = 5.0) -> Path:
        path = self.output_dir / "throughput.png"
        consume_rows = self._consume_rows()
        times = sorted(r["complete_time"] for r in consume_rows if r.get("complete_time") is not None)
        if not times:
            return self._empty_placeholder(path, "No completed requests logged")

        fig, ax = plt.subplots(figsize=(10, 5))
        t_max = max(times)
        bins = np.arange(0, t_max + window_size, window_size)
        counts, edges = np.histogram(times, bins=bins)
        rates = counts / window_size

        centers = (edges[:-1] + edges[1:]) / 2
        ax.plot(centers, rates, "b-", linewidth=1.5)
        ax.fill_between(centers, rates, alpha=0.2)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(f"Completions / {window_size}s")
        ax.set_title("Throughput Over Time")
        fig.tight_layout()
        fig.savefig(path, dpi=_FIG_DPI)
        plt.close(fig)
        return path

    @staticmethod
    def _scg_curve_data(
        staleness_values: list[int],
        span: float,
        token_values: list[int] | None = None,
    ) -> tuple[list[int], list[float]]:
        """Compute the SCG step curve from per-trajectory staleness values.

        SCG(S) = sum(tokens where staleness_true <= S) / span, for S in
        [0, max(staleness_values)].

        Factored out so tests can assert on exact numeric values without parsing a PNG.

        Args:
            staleness_values: One integer staleness per consumed trajectory.
            span: Total simulation time in seconds (the rate denominator).
            token_values: Generated tokens per consumed trajectory, positionally
                aligned with `staleness_values`. None falls back to counting
                trajectories, which is what a run logged before `generated` was
                recorded can support.

        Returns:
            xs: S values 0..max inclusive.
            ys: Corresponding SCG(S) rates, in tokens/s (or trajectories/s when
                `token_values` is None).
        """
        if not staleness_values or span <= 0:
            return [], []
        max_s = max(staleness_values)
        xs = list(range(max_s + 1))
        if token_values is None:
            ys = [sum(1 for v in staleness_values if v <= s) / span for s in xs]
        else:
            ys = [
                sum(t for v, t in zip(staleness_values, token_values) if v <= s) / span
                for s in xs
            ]
        return xs, ys

    def plot_scg_curve(self) -> Path:
        """Plot SCG(S): tokens from trajectories with staleness ≤ S, per second.

        SCG(S) is a non-decreasing step function of the integer staleness budget S.
        The denominator is ``max(complete_time)`` over all consume rows, the same
        time axis ``plot_throughput`` uses, so the rates are directly comparable
        across the two plots. The curve's last point equals the run's
        throughput by construction, since no trajectory is excluded there.

        Returns:
            Path to the saved PNG.
        """
        path = self.output_dir / "scg_curve.png"
        rows = self._consume_rows()

        # Rows from runs predating the staleness_true field are skipped rather
        # than falling back to v_min arithmetic, so the curve only reflects data
        # we can trust. If none survive the filter we fall through to placeholder.
        usable = [r for r in rows if r.get("staleness_true") is not None]
        staleness_values = [int(r["staleness_true"]) for r in usable]
        if not staleness_values:
            return self._empty_placeholder(path, "No staleness data to plot SCG curve")

        # Tokens are the goodput unit: a dispersed workload's trajectories differ
        # in length by more than an order of magnitude, so counting them weights a
        # short response the same as one 40x longer. A run logged before
        # `generated` existed falls back to the count form rather than plotting
        # zeros.
        token_values: list[int] | None = [int(r.get("generated", 0)) for r in usable]
        if token_values is not None and not any(token_values):
            token_values = None

        complete_times = [
            float(r["complete_time"])
            for r in rows
            if r.get("complete_time") is not None
        ]
        # Fall back to the event timestamp when complete_time is absent everywhere.
        span = max(complete_times) if complete_times else max(float(r["t"]) for r in rows)
        if span <= 0:
            span = 1.0  # guard: avoid division by zero on pathological input

        xs, ys = self._scg_curve_data(staleness_values, span, token_values)

        fig, ax = plt.subplots(figsize=(8, 5))
        # step(where='post') is the correct representation: SCG(S) holds constant
        # from integer S until the next integer, which is what 'post' draws.
        # Scatter markers make each defined S value explicit.
        ax.step(xs, ys, where="post", color="steelblue", linewidth=2)
        ax.scatter(xs, ys, color="steelblue", s=40, zorder=3)
        ax.set_xlabel("Staleness budget S (weight updates)")
        unit = "trajectories / s" if token_values is None else "tokens / s"
        ax.set_ylabel(f"SCG(S)  [{unit}]")
        ax.set_title("Staleness-Constrained Goodput")
        ax.set_xticks(xs)
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=_FIG_DPI)
        plt.close(fig)
        return path

    def _running_total_series(self) -> tuple[list[float], list[int]]:
        """Sum `num_running_reqs` across instances on the union of their sample times.

        Instances log on their own commit events, so their timestamps differ;
        carrying each instance's last value forward is what makes the sum an
        honest step function rather than a sum of unaligned samples.
        """
        series = []
        for instance_id in self._instance_ids():
            rows = list(self.store.iter(f"instance/{instance_id}"))
            if rows:
                series.append(
                    ([row["t"] for row in rows], [row["num_running_reqs"] for row in rows])
                )
        if not series:
            return [], []
        times = sorted({t for ts, _ in series for t in ts})
        totals = []
        for t in times:
            total = 0
            for ts, values in series:
                index = bisect_right(ts, t) - 1
                if index >= 0:
                    total += values[index]
            totals.append(total)
        return times, totals

    def plot_agentic_timeline(self) -> Path:
        """Parked-on-tool trajectories and running requests over time.

        The agentic-specific curve: a trajectory waiting for its tool call holds
        no engine slot and no KV, so occupancy alone cannot show it. Both sides
        write this the same way, as a `park` request event when a turn ends and a
        `resume` when the call returns: the simulator emits them under
        `telemetry.level=full`, and the real-run converter under
        `--include-agentic-turns`. A store without them gets a placeholder rather
        than an empty-looking figure.
        """
        path = self.output_dir / "agentic_timeline.png"
        events = [
            (row["t"], row["event"])
            for row in self.store.iter("request")
            if row.get("event") in ("park", "resume")
        ]
        if not events:
            return self._empty_placeholder(
                path,
                "No agentic turn telemetry (set telemetry.level=full, or convert with --include-agentic-turns)",
            )
        events.sort()
        times: list[float] = []
        parked: list[int] = []
        count = 0
        for t, event in events:
            count += 1 if event == "park" else -1
            times.append(t)
            parked.append(count)
        running_times, running = self._running_total_series()

        fig, (parked_ax, running_ax) = plt.subplots(
            2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [1, 1]}
        )
        for ax in (parked_ax, running_ax):
            for start, end in self._train_intervals():
                ax.axvspan(start, end, color=_TRAIN_WINDOW_SHADE, alpha=0.35, zorder=0)
        parked_ax.step(times, parked, where="post", color=_ORANGE, zorder=2)
        parked_ax.fill_between(times, parked, step="post", color=_ORANGE, alpha=0.25, zorder=1)
        parked_ax.set_ylabel("parked on\ntool call")
        if running_times:
            running_ax.step(running_times, running, where="post", color=_AQUA, zorder=2)
            running_ax.fill_between(
                running_times, running, step="post", color=_AQUA, alpha=0.2, zorder=1
            )
        running_ax.set_ylabel("running\nrequests")
        running_ax.set_xlabel(self.time_label)
        fig.suptitle("Agentic Timeline")
        fig.tight_layout()
        fig.savefig(path, dpi=_FIG_DPI)
        plt.close(fig)
        return path

    def plot_all(self) -> list[Path]:
        return [
            self.plot_instance_load(),
            self.plot_rollout_step(),
            self.plot_staleness_distribution(),
            self.plot_request_timeline(),
            self.plot_throughput(),
            self.plot_scg_curve(),
            self.plot_agentic_timeline(),
        ]
