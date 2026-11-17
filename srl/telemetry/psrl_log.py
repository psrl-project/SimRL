"""Convert a PSRL run's log directory into the simulator's own telemetry streams.

A real PSRL run and a SimRL simulation describe the same thing: rollout
instances filling up and draining while training blocks the loop, but they
record it in different places and different formats. This module bridges the
two by rewriting a PSRL log directory into the exact `JsonlStore` streams that
`srl.telemetry.writer.SimTelemetry` emits, so that
`srl.visualizer.plots.SimPlotter` renders both with one implementation
instead of two that drift apart.

The mapping is close to a rename, because the PSRL engine sink already uses the
field names the simulator uses (`num_running_reqs`, `num_waiting_reqs`,
`kv_cache_usage`). Three things do need real work:

- **Role filtering.** Validation replicas write the same stats files as rollout
  replicas, and the rows carry no role field. The role lives only in the
  `DPLBStatCollector_{role}_I{n}.log` filenames, so that is what selects them.
- **Two clocks.** The JSONL sinks stamp UTC, the Python text logs stamp naive
  local time. `infer_utc_offset_hours` recovers the offset.
- **Training phases.** The simulator logs `recompute_time`, `train_time` and
  `sync_time` as one record. PSRL scatters the same three across a controller
  log and the per-rank train worker logs, as begin/end markers.

Nothing here writes to the PSRL directory: it is opened read-only.
"""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .._logging import srl_logger
from ..workload.agentic import AgenticGroup, AgenticTrajectory, ToolTurn, write_agentic_trace
from ..workload.trace import RequestGroup, write_group_trace
from .store import JsonlStore

# Text-log lines start with the `ray_logger` timestamp, e.g.
# "2026-09-04 01:17:42,684 - ray_logger.py - 73 - [End Event] TRAIN ...".
_TEXT_TIMESTAMP = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})")
_TEXT_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S,%f"

# Instance index as it appears in `DPLBStatCollector_rollout_I3.log` and in
# `stats_r3_dp0.jsonl`. Both spellings identify the same replica.
_ROLE_LOG_INSTANCE = re.compile(r"_I(\d+)\.log$")
_STATS_INSTANCE = re.compile(r"^stats_r(\d+)_dp(\d+)\.jsonl$")

# Real-world UTC offsets are whole quarter hours, so rounding the measured
# difference to this grid removes the few seconds of skew between the last
# text-log line and the last stats sample.
_OFFSET_QUANTUM_S = 15 * 60


@dataclass(frozen=True)
class PsrlLogLayout:
    """Where each fact lives inside a PSRL log directory.

    Every filename and marker is a field rather than a literal in the parsing
    code, so a run that names things differently is handled by overriding the
    field instead of editing this module.

    Args:
        stats_glob: Per-engine vLLM scheduler stats, one JSON object per line.
        role_log_glob: Per-replica collector log. `{role}` is substituted.
        role: Which replica role to plot. Validation replicas write the same
            stats files, so this is what separates rollout from eval.
        gateway_stats: Router queue depth samples, one JSON object per line.
        phase_log: Controller log holding the recompute-phase begin marker.
        train_worker_glob: Per-rank train worker logs holding train and sync.
        recompute_begin_marker: Regex marking the start of the log-prob
            recomputation forward pass, which is where the training block
            begins.
        train_begin_marker: Regex marking the start of the optimizer step.
        train_end_marker: Regex marking the end of the optimizer step.
        sync_end_marker: Regex marking the end of the weight push, which is
            where the training block ends.
    """

    stats_glob: str = "stats_r*_dp*.jsonl"
    role_log_glob: str = "DPLBStatCollector_{role}_I*.log"
    role: str = "rollout"
    gateway_stats: str = "smg_routing_status.jsonl"
    phase_log: str = "MainRayTrainer.log"
    train_worker_glob: str = "TrainWorker_R*.log"
    recompute_begin_marker: str = r"\[SWITCH\] switch_to_trainer_mode"
    train_begin_marker: str = r"\[Begin Event\] TRAIN"
    train_end_marker: str = r"\[End Event\] TRAIN"
    sync_end_marker: str = r"\[End Event\] PUSH"
    trajectory_glob: str = "trajectories/v*/*.txt"
    route_trace: str = "route_trace.log"


@dataclass
class ConversionSummary:
    """What `convert_psrl_logs` found, for the CLI to report back.

    Args:
        instance_ids: Replica indices written as `instance/*` streams.
        dropped_instance_ids: Replica indices skipped because their role did
            not match.
        n_instance_rows: Occupancy samples written across all instances.
        n_train_steps: Training blocks written to the `train` stream.
        n_gateway_rows: Router queue samples written to the `gateway` stream.
        duration_s: Wall-clock span covered by the instance streams.
        utc_offset_hours: Offset applied to the naive text-log timestamps.
        mean_recompute_s: Mean log-prob recomputation time per step.
        mean_train_s: Mean optimizer step time per step.
        mean_sync_s: Mean weight push time per step.
    """

    instance_ids: list[int] = field(default_factory=list)
    dropped_instance_ids: list[int] = field(default_factory=list)
    n_instance_rows: int = 0
    n_train_steps: int = 0
    n_gateway_rows: int = 0
    duration_s: float = 0.0
    utc_offset_hours: float = 0.0
    mean_recompute_s: float = 0.0
    mean_train_s: float = 0.0
    mean_sync_s: float = 0.0
    n_agentic_turn_events: int = 0


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _utc_seconds(stamp: str) -> float:
    """Epoch seconds from an ISO-8601 stamp that carries its own offset."""
    return datetime.fromisoformat(stamp).timestamp()


def _naive_seconds(stamp: str) -> float:
    """Epoch seconds from a naive text-log stamp, read as if it were UTC.

    The result is not a real instant. It is off by exactly the writer's UTC
    offset, which `infer_utc_offset_hours` measures and removes.
    """
    parsed = datetime.strptime(stamp, _TEXT_TIMESTAMP_FORMAT)
    return parsed.replace(tzinfo=timezone.utc).timestamp()


def _marker_times(path: Path, marker: str) -> list[float]:
    """Naive epoch seconds of every line in `path` matching `marker`."""
    pattern = re.compile(marker)
    times = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stamp = _TEXT_TIMESTAMP.match(line)
            if stamp is not None and pattern.search(line):
                times.append(_naive_seconds(stamp.group(1)))
    return times


def _last_text_log_time(log_dir: Path, layout: PsrlLogLayout) -> float:
    """Naive epoch seconds of the newest timestamped line in the text logs.

    Only the logs this module already reads are scanned, so the anchor cannot
    be dragged by an unrelated file that happened to outlive the run.
    """
    paths = [log_dir / layout.phase_log, *sorted(log_dir.glob(layout.train_worker_glob))]
    times = [t for path in paths if path.is_file() for t in _marker_times(path, r"")]
    if not times:
        raise ValueError(
            f"No timestamped lines found in {layout.phase_log} or {layout.train_worker_glob} under "
            f"{log_dir!s}, so the local-time offset cannot be inferred. Pass an explicit offset."
        )
    return max(times)


def infer_utc_offset_hours(log_dir: Path, layout: PsrlLogLayout, stats_rows: dict[int, list[dict]]) -> float:
    """Recover the UTC offset the text logs were written in.

    The JSON sinks stamp UTC while the Python text logs stamp naive local time,
    so the two cannot be placed on one axis until the offset is known. Both
    clocks are anchored at the *end* of the run, where the last text-log line
    and the last stats sample are within seconds of each other, and the
    difference is rounded onto the quarter-hour grid that real UTC offsets live
    on.

    Anchoring at the start would not work: the controller begins logging
    minutes before the engines come up, and that gap is genuine rather than
    clock skew.

    Args:
        log_dir: Directory holding the run's logs.
        layout: Which files to read.
        stats_rows: Already-parsed stats rows, keyed by replica index.

    Returns:
        The offset in hours, positive east of UTC.
    """
    last_stats = max(_utc_seconds(rows[-1]["ts"]) for rows in stats_rows.values() if rows)
    raw = _last_text_log_time(log_dir, layout) - last_stats
    offset_s = round(raw / _OFFSET_QUANTUM_S) * _OFFSET_QUANTUM_S
    srl_logger.info(
        "Inferred a UTC offset of %+.2f h for the text logs (raw gap %.1f s, residual %+.1f s).",
        offset_s / 3600.0,
        raw,
        raw - offset_s,
    )
    return offset_s / 3600.0


def _instance_ids_for_role(log_dir: Path, layout: PsrlLogLayout) -> list[int]:
    """Replica indices whose collector log matches `layout.role`.

    The stats rows themselves carry no role, and an idle rollout replica is
    indistinguishable from a paused validation one by content alone, so the
    filenames are the only trustworthy source.
    """
    pattern = layout.role_log_glob.format(role=layout.role)
    ids = []
    for path in sorted(log_dir.glob(pattern)):
        matched = _ROLE_LOG_INSTANCE.search(path.name)
        if matched is not None:
            ids.append(int(matched.group(1)))
    return sorted(set(ids))


def _stats_paths_by_instance(log_dir: Path, layout: PsrlLogLayout) -> dict[int, Path]:
    paths = {}
    for path in sorted(log_dir.glob(layout.stats_glob)):
        matched = _STATS_INSTANCE.match(path.name)
        if matched is not None:
            paths[int(matched.group(1))] = path
    return paths


def _select_instances(
    log_dir: Path,
    layout: PsrlLogLayout,
    instance_ids: list[int] | None,
) -> tuple[dict[int, Path], list[int]]:
    """Resolve which stats files to convert, and which were left behind."""
    available = _stats_paths_by_instance(log_dir, layout)
    if not available:
        raise ValueError(f"No stats files matching {layout.stats_glob!r} found under {log_dir!s}.")

    if instance_ids is None:
        selected_ids = _instance_ids_for_role(log_dir, layout)
        if not selected_ids:
            pattern = layout.role_log_glob.format(role=layout.role)
            raise ValueError(
                f"No collector logs matching {pattern!r} found under {log_dir!s}, so rollout replicas "
                f"cannot be told apart from validation ones. Name the replicas explicitly instead."
            )
    else:
        selected_ids = sorted(set(instance_ids))

    missing = [iid for iid in selected_ids if iid not in available]
    if missing:
        raise ValueError(
            f"Replicas {missing} have no stats file under {log_dir!s}. "
            f"Stats files exist for replicas {sorted(available)}."
        )

    selected = {iid: available[iid] for iid in selected_ids}
    dropped = sorted(set(available) - set(selected_ids))
    return selected, dropped


def _write_agentic_turns(store: JsonlStore, route_trace: Path, origin: float) -> int:
    """
    Write one `park`/`resume` request event per tool-call wait, plus the `agent` stream.

    On the real side a trajectory's tool wait is the gap between a turn's `pop`
    and the next turn's `route`, so that pair of events is the exact analogue of
    the simulator's park/resume calls. Rows carry only what the timeline plot
    reads (`t`, `event`, `rid`, `group_id`, `prompt_len`) rather than the full
    request schema, which describes a single engine-level request.

    Every park/resume boundary is also a change to how many trajectories are in
    a tool call, which is folded into one `agent` row per boundary. The real
    side cannot tell a tool wait from a scheduler hold or a session, so
    `n_held`, `n_sessions`, `continues` and `hangs` are written as None rather
    than a guessed 0.

    Args:
        store: Destination store.
        route_trace: The run's `route_trace.log`.
        origin: Epoch seconds the other streams are rebased against.

    Returns:
        int: Number of `request` rows written.
    """
    if not route_trace.is_file():
        raise ValueError(f"No route trace at {route_trace!s}, so agentic turns cannot be read.")
    events_by_rid, prompt_id_by_rid = _parse_route_events(route_trace)
    written = 0
    changes: list[tuple[float, int]] = []
    for rid, events in events_by_rid.items():
        ordered = sorted(events, key=lambda event: (event[0], event[1] == "pop"))
        if len(ordered) < 2:
            continue
        prompt_len = ordered[0][2]
        group_id = prompt_id_by_rid[rid]
        for index, (t, kind, _, _) in enumerate(ordered):
            if kind != "pop" or index + 1 >= len(ordered):
                continue
            park_t = t - origin
            resume_t = ordered[index + 1][0] - origin
            store.write(
                "request",
                t=park_t,
                event="park",
                rid=rid,
                group_id=group_id,
                prompt_len=prompt_len,
            )
            store.write(
                "request",
                t=resume_t,
                event="resume",
                rid=rid,
                group_id=group_id,
                prompt_len=prompt_len,
            )
            written += 2
            changes.append((park_t, 1))
            changes.append((resume_t, -1))

    returns = in_tool = 0
    for t, delta in sorted(changes):
        in_tool += delta
        returns += delta < 0
        store.write(
            "agent",
            t=t,
            n_in_tool=in_tool,
            n_held=None,
            n_sessions=None,
            returns=returns,
            continues=None,
            hangs=None,
        )
    return written


def _train_phases(
    log_dir: Path,
    layout: PsrlLogLayout,
    utc_offset_hours: float,
) -> list[tuple[float, float, float, float]]:
    """Rebuild each training block as `(start, recompute, train, sync)`.

    PSRL records the block as four markers rather than one record: the
    controller logs the switch into trainer mode (where the log-prob
    recomputation forward pass begins), and every train worker rank logs the
    begin and end of the optimizer step and the end of the weight push.

    Ranks are unioned rather than sampled: the earliest begin and the latest
    end across ranks is the interval during which the trainer was busy, which
    is what the plot is claiming. Picking one rank would understate it.

    Returns:
        One tuple per training step, in chronological order. The three
        durations are contiguous and sum to the block's total length.
    """
    offset_s = utc_offset_hours * 3600.0
    phase_path = log_dir / layout.phase_log
    if not phase_path.is_file():
        raise ValueError(f"No phase log at {phase_path!s}, so training blocks cannot be located.")

    recompute_starts = _marker_times(phase_path, layout.recompute_begin_marker)
    if not recompute_starts:
        raise ValueError(
            f"No lines matching {layout.recompute_begin_marker!r} in {phase_path!s}, "
            f"so training blocks cannot be located."
        )

    worker_paths = sorted(log_dir.glob(layout.train_worker_glob))
    if not worker_paths:
        raise ValueError(
            f"No train worker logs matching {layout.train_worker_glob!r} under {log_dir!s}, "
            f"so training and sync times cannot be recovered."
        )

    per_rank = {}
    for path in worker_paths:
        per_rank[path.name] = (
            _marker_times(path, layout.train_begin_marker),
            _marker_times(path, layout.train_end_marker),
            _marker_times(path, layout.sync_end_marker),
        )

    counts = {name: (len(b), len(e), len(s)) for name, (b, e, s) in per_rank.items()}
    distinct = set(counts.values())
    if len(distinct) != 1:
        raise ValueError(
            f"Train worker logs disagree on how many training steps they saw: {counts}. "
            f"The run is probably incomplete or the markers are mismatched."
        )

    n_begin, n_end, n_sync = distinct.pop()
    if not n_end or n_end != n_sync or not 0 <= n_begin - n_end <= 1:
        raise ValueError(
            f"Train worker logs hold {n_begin} train-begin, {n_end} train-end and {n_sync} sync-end "
            f"markers. Every completed step needs both an end and a push, and at most one trailing "
            f"begin may lack them."
        )

    # A run interrupted mid-step leaves trailing markers with no completed step
    # behind them (a train-begin whose step never ended), so pair the step
    # markers from the front and drop the remainder.
    n_steps = min(n_begin, n_end, n_sync)
    if n_begin != n_steps:
        srl_logger.warning(
            "Found %d train-begin, %d train-end and %d sync-end markers, so only %d complete "
            "training step(s) can be paired; the trailing begin is dropped.",
            n_begin,
            n_end,
            n_sync,
            n_steps,
        )

    train_begins = [min(per_rank[name][0][i] for name in per_rank) for i in range(n_steps)]
    train_ends = [max(per_rank[name][1][i] for name in per_rank) for i in range(n_steps)]
    sync_ends = [max(per_rank[name][2][i] for name in per_rank) for i in range(n_steps)]

    phases = []
    for i in range(n_steps):
        # The step's recompute begins at the latest trainer switch before its
        # optimizer step, not the i-th switch: a run can switch into trainer
        # mode without producing a step (an aborted batch, a warmup pass), and
        # index-wise pairing then attributes the wrong interval to every later
        # step.
        preceding = bisect_right(recompute_starts, train_begins[i])
        if preceding == 0:
            raise ValueError(
                f"Training block {i} begins before any recompute marker, so the marker "
                f"patterns are probably matching the wrong lines."
            )
        recompute_start = recompute_starts[preceding - 1]
        start = recompute_start - offset_s
        recompute_s = train_begins[i] - recompute_start
        train_s = train_ends[i] - train_begins[i]
        sync_s = sync_ends[i] - train_ends[i]
        if min(recompute_s, train_s, sync_s) < 0.0:
            raise ValueError(
                f"Training block {i} has markers out of order (recompute {recompute_s:.2f}s, "
                f"train {train_s:.2f}s, sync {sync_s:.2f}s). The marker patterns are probably "
                f"matching the wrong lines."
            )
        phases.append((start, recompute_s, train_s, sync_s))
    return phases


def _write_instances(
    store: JsonlStore,
    stats_rows: dict[int, list[dict]],
    origin: float,
) -> int:
    n_rows = 0
    for instance_id, rows in stats_rows.items():
        for row in rows:
            store.write(
                f"instance/{instance_id}",
                t=_utc_seconds(row["ts"]) - origin,
                instance_id=instance_id,
                num_running_reqs=row["num_running_reqs"],
                num_waiting_reqs=row["num_waiting_reqs"],
                kv_cache_usage=row["kv_cache_usage"],
            )
            n_rows += 1
    return n_rows


def _write_gateway(store: JsonlStore, path: Path, origin: float) -> int:
    if not path.is_file():
        srl_logger.info("No gateway stats at %s, so the queue-depth row is omitted.", str(path))
        return 0
    n_rows = 0
    for row in _read_jsonl(path):
        store.write(
            "gateway",
            t=_utc_seconds(row["ts"]) - origin,
            queue_len=row["queue_len"],
            pending_request_num=row["pending_request_num"],
            running_request_num=row["running_request_num"],
        )
        n_rows += 1
    return n_rows


def convert_psrl_logs(
    log_dir: str | Path,
    store: JsonlStore,
    layout: PsrlLogLayout | None = None,
    instance_ids: list[int] | None = None,
    utc_offset_hours: float | None = None,
    include_agentic_turns: bool = False,
) -> ConversionSummary:
    """Rewrite a PSRL log directory into simulator-shaped telemetry streams.

    Writes `instance/{id}`, `train` and `gateway` into `store`, using the same
    field names `SimTelemetry` writes, so `SimPlotter` needs no knowledge of
    where the records came from. Times are rebased so that zero is the first
    engine stats sample, matching the simulator's time-since-start axis.

    Args:
        log_dir: A PSRL run's log directory. Opened read-only.
        store: Destination store, typically rooted at `<output_dir>/logs`.
        layout: Which files and markers to read. Defaults to the layout PSRL
            writes today.
        instance_ids: Replica indices to convert. When None, they are taken
            from the collector logs matching `layout.role`.
        utc_offset_hours: Offset the text logs were written in. When None, it
            is inferred from the two clocks.
        include_agentic_turns: Parse `route_trace.log` and write a `park`/`resume`
            pair on the `request` stream for every tool-call wait. Off by default
            because it is the agentic timeline plot's input, not part of the
            occupancy comparison.

    Returns:
        A summary of what was converted, for the caller to report.

    Raises:
        ValueError: If the directory is missing files this conversion needs, or
            if the training markers cannot be paired into steps.
    """
    log_dir = Path(log_dir)
    if not log_dir.is_dir():
        raise ValueError(f"No PSRL log directory at {log_dir!s}.")
    layout = layout or PsrlLogLayout()

    stats_paths, dropped = _select_instances(log_dir, layout, instance_ids)
    stats_rows = {iid: _read_jsonl(path) for iid, path in stats_paths.items()}
    empty = sorted(iid for iid, rows in stats_rows.items() if not rows)
    if empty:
        raise ValueError(f"Replicas {empty} have empty stats files under {log_dir!s}, so there is nothing to plot.")

    if utc_offset_hours is None:
        utc_offset_hours = infer_utc_offset_hours(log_dir, layout, stats_rows)

    origin = min(_utc_seconds(rows[0]["ts"]) for rows in stats_rows.values())
    last = max(_utc_seconds(rows[-1]["ts"]) for rows in stats_rows.values())
    duration_s = last - origin

    n_instance_rows = _write_instances(store, stats_rows, origin)
    n_gateway_rows = _write_gateway(store, log_dir / layout.gateway_stats, origin)
    n_agentic_turn_events = (
        _write_agentic_turns(store, log_dir / layout.route_trace, origin)
        if include_agentic_turns
        else 0
    )

    phases = _train_phases(log_dir, layout, utc_offset_hours)
    recompute_total = train_total = sync_total = 0.0
    for version, (start, recompute_s, train_s, sync_s) in enumerate(phases, start=1):
        start -= origin
        end = start + recompute_s + train_s + sync_s
        store.write(
            "train",
            t=end,
            start=start,
            end=end,
            dt=end - start,
            version=version,
            recompute_time=recompute_s,
            train_time=train_s,
            sync_time=sync_s,
        )
        recompute_total += recompute_s
        train_total += train_s
        sync_total += sync_s

    _check_phases_within_span(phases, origin, duration_s)

    n_steps = len(phases)
    return ConversionSummary(
        instance_ids=sorted(stats_paths),
        dropped_instance_ids=dropped,
        n_instance_rows=n_instance_rows,
        n_train_steps=n_steps,
        n_gateway_rows=n_gateway_rows,
        duration_s=duration_s,
        utc_offset_hours=utc_offset_hours,
        mean_recompute_s=recompute_total / n_steps if n_steps else 0.0,
        mean_train_s=train_total / n_steps if n_steps else 0.0,
        mean_sync_s=sync_total / n_steps if n_steps else 0.0,
        n_agentic_turn_events=n_agentic_turn_events,
    )


def extract_workload_trace(
    log_dir: str | Path,
    output_path: str | Path,
    group_size: int,
    layout: PsrlLogLayout | None = None,
    max_output_tokens: int = 0,
    grouping: str = "prompt_id",
) -> Path:
    """Write the lengths the engine actually generated as a joint group trace.

    Simulating a synthetic length distribution leaves workload mismatch
    entangled with cost-model error: a divergent KV curve could be either.
    Replaying the run's own lengths removes that ambiguity and leaves the cost
    models as the only thing under test.

    The lengths come from `route_trace.log`'s `pop` events, **not** from the
    trajectory dumps. The dumps record the final training sample, truncated to
    the response cap, while the engine can generate past that cap before a
    request is interrupted. Sourcing from the dumps therefore understates
    generation.

    A request interrupted by a weight update pops twice, and its
    `response_tokens` is cumulative across iterations, so the final pop already
    carries the whole generation. Only `status="completed"` pops are read.

    Unlike verl's request trace, PSRL's `route_trace.log` records `prompt_id`
    on every route and pop. `grouping="prompt_id"` uses it to keep the
    responses of one GRPO group together and orders groups by their first
    route timestamp, which is the admission order. `grouping="request_id"`
    retains the old request_id chunking for traces that lack a prompt id; it
    reproduces the length distribution and group arity but mixes prompts.

    Args:
        log_dir: A PSRL run's log directory. Opened read-only.
        output_path: Destination JSONL trace.
        group_size: Responses per prompt (the recipe's `rollout_n`).
        layout: Which files to read.
        max_output_tokens: Generation cap the run used, for truncation stats.
            Defaults to the longest observed response.
        grouping: `prompt_id` (faithful) or `request_id` (fallback).

    Returns:
        The path written.

    Raises:
        ValueError: If no completed pop events are found.
    """
    log_dir = Path(log_dir)
    layout = layout or PsrlLogLayout()
    route_trace = log_dir / layout.route_trace
    if not route_trace.is_file():
        raise ValueError(f"No route trace at {route_trace!s}, so real generated lengths are unavailable.")

    route_times: dict[int, float] = {}
    pops_by_prompt: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    parsed: list[tuple[int, int, int]] = []
    for line in route_trace.read_text(encoding="utf-8", errors="replace").splitlines():
        stamp = _ROUTE_TRACE_TIMESTAMP.match(line)
        row = dict(_ROUTE_TRACE_FIELDS.findall(line))
        if 'event="route"' in line:
            pid, stamp = row.get("prompt_id"), stamp
            if pid is None or stamp is None:
                continue
            try:
                prompt_id = int(pid)
                when = datetime.strptime(stamp.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
            except ValueError:
                continue
            if prompt_id not in route_times or when < route_times[prompt_id]:
                route_times[prompt_id] = when
        elif 'event="pop"' in line and 'status="completed"' in line:
            pid = row.get("prompt_id")
            try:
                request_id = int(row["request_id"])
                prompt_tokens = int(row["prompt_tokens"])
                response_tokens = int(row["response_tokens"])
                prompt_id = int(pid) if pid is not None else -1
            except (KeyError, ValueError):
                continue
            parsed.append((request_id, prompt_tokens, response_tokens))
            if prompt_id >= 0:
                pops_by_prompt[prompt_id].append((request_id, prompt_tokens, response_tokens))

    if not parsed:
        raise ValueError(
            f"No completed 'pop' events in {route_trace!s}, so no generated lengths could be read. "
            f"Check that the gateway's route_trace target was enabled for this run."
        )

    if grouping == "prompt_id":
        chunks: list[tuple[float, int, list[tuple[int, int, int]]]] = []
        dropped = 0
        for prompt_id, rows in pops_by_prompt.items():
            if len(rows) != group_size:
                dropped += len(rows)
                srl_logger.warning(
                    "Dropping prompt %s with %d completed responses, not the expected %d.",
                    prompt_id,
                    len(rows),
                    group_size,
                )
                continue
            rows.sort(key=lambda row: row[0])
            chunks.append((route_times.get(prompt_id, float("inf")), prompt_id, rows))
        chunks.sort(key=lambda item: (item[0], item[1]))
        groups = [
            RequestGroup(
                group_id=index,
                prompt_len=chunk[0][1],
                output_lens=tuple(row[2] for row in chunk),
            )
            for index, (_, _, chunk) in enumerate(chunks)
        ]
        if dropped:
            srl_logger.warning(
                "Dropped %d completed responses that did not form a whole prompt group of %d.",
                dropped,
                group_size,
            )
    elif grouping == "request_id":
        if len(parsed) % group_size != 0:
            raise ValueError(
                f"Found {len(parsed)} completed requests, which is not a whole number of groups of "
                f"{group_size}. Pass the group_size this run was launched with."
            )
        parsed.sort()
        groups = [
            RequestGroup(
                group_id=index,
                prompt_len=parsed[index * group_size][1],
                output_lens=tuple(row[2] for row in parsed[index * group_size : (index + 1) * group_size]),
            )
            for index in range(len(parsed) // group_size)
        ]
    else:
        raise ValueError(f"Unknown grouping {grouping!r}; expected 'prompt_id' or 'request_id'.")

    cap = max_output_tokens or max(row[2] for row in parsed)
    srl_logger.info(
        "Extracted %d trajectories into %d groups of %d from %s (grouping=%s).",
        len(parsed),
        len(groups),
        group_size,
        str(log_dir),
        grouping,
    )
    return write_group_trace(
        groups,
        output_path,
        metadata={
            "source": str(log_dir),
            "max_output_tokens": cap,
            "group_size": group_size,
            "grouping": grouping,
            "provenance": "psrl-trajectory-dump",
        },
    )


# route_trace.log's own timestamp, e.g. "2026-10-21 09:42:09  INFO route_trace: ...".
# Second resolution only -- no finer-grained clock is available in this file.
_ROUTE_TRACE_TIMESTAMP = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
_ROUTE_TRACE_FIELDS = re.compile(r'(\w+)=("[^"]*"|\S+)')


def _parse_route_events(
    route_trace: Path,
) -> tuple[dict[int, list[tuple[float, str, int, int | None]]], dict[int, int]]:
    """
    Parse `route_trace.log` into per-request event lists.

    Returns `(events_by_rid, prompt_id_by_rid)`. Each event is
    `(t, kind, prompt_tokens, response_tokens)`; `response_tokens` is None for a
    route event and only `status="completed"` pops are kept, the same filter
    `extract_workload_trace` uses to skip an engine-level interruption rather
    than a real turn boundary.
    """
    events_by_rid: dict[int, list[tuple[float, str, int, int | None]]] = defaultdict(list)
    prompt_id_by_rid: dict[int, int] = {}
    for line in route_trace.read_text(encoding="utf-8", errors="replace").splitlines():
        if 'event="route"' in line:
            kind = "route"
        elif 'event="pop"' in line:
            kind = "pop"
        else:
            continue
        stamp = _ROUTE_TRACE_TIMESTAMP.match(line)
        if stamp is None:
            continue
        row = dict(_ROUTE_TRACE_FIELDS.findall(line))
        try:
            rid = int(row["request_id"])
            pid = int(row["prompt_id"])
            prompt_tokens = int(row["prompt_tokens"])
        except (KeyError, ValueError):
            continue
        if kind == "pop":
            if row.get("status", "").strip('"') != "completed":
                continue
            try:
                response_tokens: int | None = int(row["response_tokens"])
            except (KeyError, ValueError):
                continue
        else:
            response_tokens = None
        # UTC, not local: the gateway's Rust router stamps route_trace in UTC, the
        # same clock the stats JSONL sinks use. Parsing it as naive local time
        # still gives the right *differences* (tool latency) but shifts every
        # rebased turn event by the host's offset.
        t = datetime.strptime(stamp.group(1), "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=timezone.utc
        ).timestamp()
        events_by_rid[rid].append((t, kind, prompt_tokens, response_tokens))
        prompt_id_by_rid.setdefault(rid, pid)
    return events_by_rid, prompt_id_by_rid


def _absorb_deficit(deficit: int, first_gen_len: int, turns: list[ToolTurn]) -> int:
    """Shrink already-built turns to pay for a negative-delta boundary.

    `turns` is mutated in place, most recent turn first: `next_gen_len` is
    reduced down to a floor of 1 token before moving to the turn before it,
    so the single turn whose generation most proximately preceded the real
    truncation absorbs the first (and usually only) share of the deficit.
    `first_gen_len` is the last resort if the deficit outlives every turn.
    Floors at 1 rather than 0 for the same reason `clip_length` does
    elsewhere in this codebase: a zero-length turn is not a turn the real
    engine could have produced.

    Args:
        deficit: Positive number of tokens to remove, i.e. `-tool_tokens`
            at the boundary that went negative.
        first_gen_len: This trajectory's first-turn generation length so far.
        turns: This trajectory's turns built so far. Mutated in place.

    Returns:
        int: `first_gen_len`, reduced if the deficit reached it.
    """
    remaining = deficit
    for i in range(len(turns) - 1, -1, -1):
        if remaining <= 0:
            break
        turn = turns[i]
        take = min(remaining, turn.next_gen_len - 1)
        if take <= 0:
            continue
        turns[i] = ToolTurn(
            tool_tokens=turn.tool_tokens,
            tool_latency=turn.tool_latency,
            next_gen_len=turn.next_gen_len - take,
        )
        remaining -= take
    if remaining > 0:
        take = min(remaining, first_gen_len - 1)
        first_gen_len -= take
    return first_gen_len


def extract_agentic_workload_trace(
    log_dir: str | Path,
    output_path: str | Path,
    group_size: int,
    layout: PsrlLogLayout | None = None,
) -> Path:
    """Reconstruct multi-turn agentic trajectories from route_trace.log.

    A session's `request_id` persists across every turn of that trajectory,
    unlike the single-turn case `extract_workload_trace` reads. Each turn is
    a `route` event (admission; `prompt_tokens` is the full context so far)
    followed by a `pop` event (`response_tokens` generated that turn,
    `status="completed"` once the model stops on its own -- the same filter
    `extract_workload_trace` uses to skip an engine-level interruption
    rather than a real turn boundary). The gap between one turn's pop and
    the next turn's route is exactly a `srl.workload.agentic.ToolTurn`:
    `tool_tokens` is the accepted route's `prompt_tokens` minus this pop's
    `prompt_tokens + response_tokens`, and `tool_latency` is the wall-clock
    gap between the two timestamps.

    One `request_id` is not always one clean route-pop-route-pop chain: SMG
    can fork a trajectory on a reasoning-replay miss and run more than one
    branch concurrently under the same id before `thinking_template=
    longest_traj` picks the most informative one, so a turn boundary can see
    two or more `route`s racing and two or more `pop`s completing out of
    order. Each turn accepts exactly one route (the first one whose turn is
    not already pending) and pairs it with the one pop whose `prompt_tokens`
    matches that route's exactly; every other route or pop at that boundary
    is a discarded fork and is skipped rather than spliced into the kept
    chain as a spurious extra turn. The count of discarded events is logged.

    `prompt_id` groups a session with its GRPO siblings: a prompt the recipe
    samples `group_size` responses for shows up as exactly `group_size`
    distinct `request_id`s sharing one `prompt_id`. A run that also logs
    validation sampling (a different, smaller `rollout_n`) produces the same
    shape with a different sibling count, which is how validation groups are
    excluded here -- by sibling count, not by a separate validation marker.

    A trajectory nearing the model's context limit can have its prompt
    silently truncated on admission, which can make the arithmetic above go
    negative (the truncated prompt is shorter than the honest
    pre-truncation context the tool tokens were computed against). On the
    one real run this was built against, this affected 0.7% of turn
    boundaries (302 of 44,965, confirmed directly from `route_trace.log`),
    each dropping a mean of ~540 tokens. Simply flooring `tool_tokens` to 0
    at that boundary and continuing to accumulate forward from the old,
    pre-truncation base reproduces the engine's own truncation locally but
    never gives the dropped tokens back, so the reconstructed running total
    drifts upward of the real one for the rest of the trajectory. Compounded
    over a ~35-turn trajectory, that drift was large enough to trip
    `clip_agentic_trajectory`'s budget check early: a replay audit found the
    simulator executing a median of 28 turns per trajectory against
    route_trace's own ground truth of 35 (counted directly from route
    events, no reconstruction). `_absorb_deficit` removes the drift at its
    source: when a boundary goes negative, it still floors `tool_tokens` to
    0, but pays for the floor by shrinking the most recently built turns'
    `next_gen_len` (down to a floor of 1 token each, falling through to
    `first_gen_len` if the deficit outlasts every turn), so the
    reconstructed running total always lands back on the next real observed
    `prompt_tokens` exactly, with no forward drift. The count of corrected
    boundaries is still logged.

    Args:
        log_dir: A PSRL run's log directory. Opened read-only.
        output_path: Destination JSONL trace (srl.workload.agentic format).
        group_size: Responses per prompt (the recipe's `rollout_n`). Only
            `prompt_id`s with exactly this many distinct, fully-reconstructed
            `request_id`s are kept.
        layout: Which files to read.

    Returns:
        The path written.

    Raises:
        ValueError: If no route trace exists, or no `prompt_id` has exactly
            `group_size` completed siblings.
    """
    log_dir = Path(log_dir)
    layout = layout or PsrlLogLayout()
    route_trace = log_dir / layout.route_trace
    if not route_trace.is_file():
        raise ValueError(f"No route trace at {route_trace!s}, so no agentic trace can be extracted.")

    events_by_rid, prompt_id_by_rid = _parse_route_events(route_trace)
    if not events_by_rid:
        raise ValueError(f"No route/pop events in {route_trace!s}, so no agentic trace could be reconstructed.")

    floored_turns = 0
    orphaned_events = 0

    def build_trajectory(events: list[tuple[float, str, int, int | None]]) -> tuple[int, AgenticTrajectory]:
        nonlocal floored_turns, orphaned_events
        ordered = sorted(events, key=lambda e: (e[0], e[1] == "pop"))
        prompt_len = ordered[0][2]
        first_gen_len: int | None = None
        turns: list[ToolTurn] = []
        last_pop: tuple[float, int, int] | None = None  # (t, prompt_tokens, response_tokens) of the last accepted pop
        expected: tuple[int, float] | None = None  # (prompt_tokens, t) of the one accepted, still-open route
        for t, kind, prompt_tokens, response_tokens in ordered:
            if kind == "route":
                if last_pop is None or expected is not None:
                    # The opening admission, or a forked/retried route racing
                    # the one already accepted for this turn (SMG's
                    # reasoning-replay fork: `thinking_template=longest_traj`
                    # keeps the most informative branch and discards the
                    # rest, but every branch still logs its own route/pop
                    # pair under the same request_id). Only the first route
                    # accepted per turn is followed.
                    if expected is not None:
                        orphaned_events += 1
                    continue
                expected = (prompt_tokens, t)
            else:
                if last_pop is None:
                    first_gen_len = response_tokens
                    last_pop = (t, prompt_tokens, response_tokens)
                    continue
                if expected is None or prompt_tokens != expected[0]:
                    # A pop for a forked branch whose route was never
                    # accepted (or already completed). Matching on exact
                    # `prompt_tokens` rather than just "the next pop in
                    # timestamp order" is what prevents a discarded fork's
                    # own completion from being silently spliced into the
                    # kept chain as a spurious extra turn -- the bug that
                    # motivated this rewrite (confirmed against one real
                    # trajectory with rid=72 in the run this was built
                    # against: a forked route/pop pair at turn 2 inflated
                    # the reconstructed total by its own response_tokens
                    # before being caught here).
                    orphaned_events += 1
                    continue
                expected_prompt_tokens, route_t = expected
                last_t, last_prompt, last_resp = last_pop
                tool_tokens = expected_prompt_tokens - (last_prompt + last_resp)
                tool_latency = route_t - last_t
                if tool_tokens < 0 or tool_latency < 0:
                    floored_turns += 1
                if tool_tokens < 0 and first_gen_len is not None:
                    first_gen_len = _absorb_deficit(-tool_tokens, first_gen_len, turns)
                turns.append(
                    ToolTurn(
                        tool_tokens=max(0, tool_tokens),
                        tool_latency=max(0.0, tool_latency),
                        next_gen_len=response_tokens,
                    )
                )
                last_pop = (t, prompt_tokens, response_tokens)
                expected = None
        if first_gen_len is None:
            raise ValueError("no completed pop")
        return prompt_len, AgenticTrajectory(first_gen_len=first_gen_len, turns=tuple(turns))

    rids_by_pid: dict[int, list[int]] = defaultdict(list)
    for rid, pid in prompt_id_by_rid.items():
        rids_by_pid[pid].append(rid)

    built: list[tuple[float, int, tuple[AgenticTrajectory, ...]]] = []
    for pid, rids in rids_by_pid.items():
        if len(rids) != group_size:
            continue
        try:
            reconstructed = [build_trajectory(events_by_rid[rid]) for rid in rids]
        except ValueError:
            continue
        prompt_lens = {prompt_len for prompt_len, _ in reconstructed}
        if len(prompt_lens) != 1:
            continue
        first_t = min(e[0] for rid in rids for e in events_by_rid[rid])
        built.append((first_t, next(iter(prompt_lens)), tuple(traj for _, traj in reconstructed)))

    if not built:
        raise ValueError(
            f"No prompt_id in {route_trace!s} has exactly {group_size} completed siblings, "
            f"so no agentic group could be built. Pass the group_size this run was launched with."
        )

    built.sort(key=lambda item: item[0])
    groups = [
        AgenticGroup(group_id=index, prompt_len=prompt_len, trajectories=trajectories)
        for index, (_, prompt_len, trajectories) in enumerate(built)
    ]

    srl_logger.info(
        "Extracted %d agentic trajectories into %d groups of %d from %s "
        "(%d turn boundaries floored to 0 by context truncation near the model's length limit; "
        "%d route/pop events discarded as orphaned forks of an already-accepted turn).",
        sum(len(g.trajectories) for g in groups),
        len(groups),
        group_size,
        str(log_dir),
        floored_turns,
        orphaned_events,
    )
    return write_agentic_trace(
        groups,
        output_path,
        metadata={
            "source": str(log_dir),
            "group_size": group_size,
            "provenance": "psrl-route-trace-agentic",
        },
    )


def _check_phases_within_span(
    phases: list[tuple[float, float, float, float]],
    origin: float,
    duration_s: float,
    tolerance_s: float = 60.0,
) -> None:
    """Warn when the offset-corrected training blocks fall outside the run.

    A wrong UTC offset moves the training blocks by whole hours while leaving
    the instance streams untouched, which would otherwise show up only as an
    empty-looking figure. The blocks may legitimately start slightly before the
    first stats sample, hence the tolerance.
    """
    if not phases:
        return
    first = phases[0][0] - origin
    last = phases[-1][0] - origin + sum(phases[-1][1:])
    if first < -tolerance_s or last > duration_s + tolerance_s:
        srl_logger.warning(
            "Training blocks span %.1f s to %.1f s but the engine stats only cover 0.0 s to %.1f s. "
            "The inferred local-time offset is probably wrong.",
            first,
            last,
            duration_s,
        )
