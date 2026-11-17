"""Compare a simulated agentic run against the real PSRL run it replays.

Both sides are measured the same way: per-instance occupancy sampled over time,
time-weighted by each sample's own interval, plus per-turn service time (route ->
pop) from the real trace and (admit -> park) from the simulation's telemetry.
The definition matters: a mean over samples, unweighted and including or
excluding idle, gives a different number at every convention, so this script is
the one place that fixes it.

Usage:
    python examples/analysis/agentic_alignment_table.py \
        --sim outputs/simulate/swe_gym_7b_kv40360_psrl \
        --log-dir <psrl run dir> \
        --since 2026-08-03T14:33:59 --until 2026-08-03T14:46:12 \
        --rid-max 1000000
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

_FIELD = re.compile(r'(\w+)=("[^"]*"|\S+)')
_TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


def _weighted(
    series: dict[str, list[tuple[float, int, float]]],
    a: float | None = None,
    b: float | None = None,
) -> dict[str, float]:
    """Time-weighted occupancy over one or both sides' sample streams."""
    busy_num = busy_den = run_w = kv_w = 0.0
    peak = 0.0
    busy_run: list[int] = []
    busy_kv: list[float] = []
    for rows in series.values():
        rows = sorted(rows)
        rows = [r for r in rows if (a is None or r[0] >= a) and (b is None or r[0] <= b)]
        # An instance with no traffic at all in the window is not part of the
        # deployment under test: a run colocated with validation logs stat files
        # for engines this workload never touched, and counting their zeros would
        # divide the busy fraction by the fleet size rather than the used fleet.
        if not rows or max(run for _, run, _ in rows) == 0:
            continue
        for i, (t, run, kv) in enumerate(rows):
            if i + 1 < len(rows):
                dt = rows[i + 1][0] - t
            elif i:
                dt = t - rows[i - 1][0]
            else:
                dt = 1.0
            dt = max(dt, 0.0)
            busy_den += dt
            busy_num += dt * (1.0 if run > 0 else 0.0)
            run_w += dt * run
            kv_w += dt * kv
            peak = max(peak, kv)
            if run > 0:
                busy_run.append(run)
                busy_kv.append(kv)
    if not busy_den:
        raise SystemExit("No samples in the requested window.")
    return {
        "busy": busy_num / busy_den,
        "mean_run": run_w / busy_den,
        "mean_kv": kv_w / busy_den,
        "peak_kv": peak,
        "busy_run": sum(busy_run) / len(busy_run),
        "busy_kv": sum(busy_kv) / len(busy_kv),
        "samples": float(sum(len(v) for v in series.values())),
    }


def _sim_series(root: Path) -> dict[str, list[tuple[float, int, float]]]:
    series = {}
    for path in glob.glob(str(root / "logs" / "instance" / "*.jsonl")):
        rows = []
        for line in Path(path).open(encoding="utf-8"):
            record = json.loads(line)
            rows.append((record["t"], record["num_running_reqs"], record["kv_cache_usage"]))
        if rows:
            series[path] = rows
    return series


def _real_series(log_dir: Path) -> dict[str, list[tuple[float, int, float]]]:
    series = {}
    for path in glob.glob(str(log_dir / "stats_r*_dp0.jsonl")):
        rows = []
        for line in Path(path).open(encoding="utf-8"):
            record = json.loads(line)
            rows.append(
                (
                    datetime.fromisoformat(record["ts"]).timestamp(),
                    int(record.get("num_running_reqs") or 0),
                    float(record.get("kv_cache_usage") or 0.0),
                )
            )
        if rows:
            series[path] = rows
    return series


def _percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def _sim_service(root: Path) -> list[float]:
    events: dict[int, list[tuple[float, str]]] = defaultdict(list)
    for line in (root / "logs" / "request.jsonl").open(encoding="utf-8"):
        record = json.loads(line)
        events[record["rid"]].append((record["t"], record["event"]))
    service = []
    for entries in events.values():
        started = None
        for t, kind in sorted(entries):
            if kind in ("admit", "resume"):
                started = t
            elif kind == "park" and started is not None:
                service.append(t - started)
                started = None
    return service


def _real_service(log_dir: Path, since: float, until: float, rid_max: int) -> list[float]:
    routes: dict[int, dict[int, float]] = defaultdict(dict)
    pops: dict[int, dict[int, float]] = defaultdict(dict)
    for line in (log_dir / "route_trace.log").open(encoding="utf-8", errors="replace"):
        if 'event="route"' not in line and 'event="pop"' not in line:
            continue
        record = dict(_FIELD.findall(line))
        rid = int(record["request_id"])
        if rid_max and rid >= rid_max:
            continue
        t = datetime.strptime(_TS.match(line).group(1), "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=timezone.utc
        ).timestamp()
        if not (since <= t <= until):
            continue
        prompt = int(record["prompt_tokens"])
        if 'event="route"' in line:
            routes[rid].setdefault(prompt, t)
        else:
            pops[rid][prompt] = t
    service = []
    for rid, prompts in pops.items():
        for prompt, pop_t in prompts.items():
            if prompt in routes[rid]:
                service.append(pop_t - routes[rid][prompt])
    return service


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", required=True, type=Path)
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument("--since", required=True, help="UTC ISO start of the real window.")
    parser.add_argument("--until", required=True, help="UTC ISO end of the real window.")
    parser.add_argument(
        "--rid-max",
        type=int,
        default=0,
        help="Keep only request ids below this: the training namespace when a run also logged validation.",
    )
    args = parser.parse_args()
    since = datetime.fromisoformat(args.since).replace(tzinfo=timezone.utc).timestamp()
    until = datetime.fromisoformat(args.until).replace(tzinfo=timezone.utc).timestamp()

    real = _weighted(_real_series(args.log_dir), since, until)
    sim = _weighted(_sim_series(args.sim), None, None)
    real_service = _real_service(args.log_dir, since, until, args.rid_max)
    sim_service = _sim_service(args.sim)

    print(f"{'metric':<22}{'real':>12}{'sim':>12}{'sim/real':>10}")
    for key, label in (
        ("busy", "busy fraction"),
        ("mean_run", "mean running (tw)"),
        ("busy_run", "mean running (busy)"),
        ("mean_kv", "mean KV (tw)"),
        ("busy_kv", "mean KV (busy)"),
        ("peak_kv", "peak KV"),
    ):
        print(f"{label:<22}{real[key]:>12.3f}{sim[key]:>12.3f}{sim[key] / real[key]:>10.2f}")
    print(
        f"{'service p50 (s)':<22}{_percentile(real_service, 0.5):>12.2f}"
        f"{_percentile(sim_service, 0.5):>12.2f}"
        f"{_percentile(sim_service, 0.5) / _percentile(real_service, 0.5):>10.2f}"
    )
    print(
        f"{'service p90 (s)':<22}{_percentile(real_service, 0.9):>12.2f}"
        f"{_percentile(sim_service, 0.9):>12.2f}"
        f"{_percentile(sim_service, 0.9) / _percentile(real_service, 0.9):>10.2f}"
    )
    print(f"\nreal samples {int(real['samples'])}, sim samples {int(sim['samples'])}")
    print(f"real turns {len(real_service)}, simulated turns {len(sim_service)}")


if __name__ == "__main__":
    main()
