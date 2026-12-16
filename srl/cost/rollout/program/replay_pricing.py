"""Calibrate exposed FULL replay cost across independent engine processes."""

import math
from collections import defaultdict
from functools import lru_cache
from statistics import mean, median

from .replica_steps import world_size
from .submission import SubmissionHistory


def replay_keys(graph, labels):
    """Select only device computation inside a native replay, retaining all dependency edges."""
    eligible = set()
    excluded = set()
    for (_, prices), slots in zip(graph["nodes"], graph["release_slots"], strict=True):
        for (pid, scale), (first, last) in zip(prices, slots, strict=True):
            rank, mode, kind, owner = labels[pid][:4]
            inside = (
                mode == "FULL"
                and kind in ("attention", "compute")
                and owner.startswith("fx/")
                and len(prices) == 1
                and first == last
                and first >= 0
                and graph["launch_kinds"][rank][first] == 1
            )
            (eligible if inside else excluded).add((pid, tuple(scale)))
    return eligible - excluded


def checked_price(value, pid):
    if not 0 <= value < math.inf:
        raise ValueError(f"Invalid operator price for {pid}.")
    return value


def apply_replay(values, keys, factor):
    for key in keys:
        values[key] = checked_price(values[key] * factor, key[0])


def process_windows(root):
    """Use only repeated, unsampled, non-JIT steps from the independent calibration prompts."""
    from srl.cost.graph.evidence import read

    from .capture import bucket, features, inventory, rank_times, trajectory

    record = inventory(root)
    domain = record["domain"]
    size = world_size(domain)
    history = SubmissionHistory()
    windows = defaultdict(dict)
    for call in record["calls"]:
        folder = root / call["folder"]
        steps = trajectory(folder, domain)
        ranks = rank_times(folder, steps, size)
        events = []
        if record.get("submission_probe"):
            events = [read(folder / f"compilation-rank{rank}.json")["events"] for rank in range(size)]
        for bid, step in steps.items():
            x = features(step)
            dispatch = bucket(x)
            state = history.advance(dispatch)
            if x[:2] != ("FULL", "decode") or state != "repeated" or call.get("cycle", 0):
                continue
            if step["sample"] or any(row[bid] for row in events):
                continue
            windows[dispatch][call["folder"], bid, x] = max(rank[bid] for rank in ranks)
    return windows


def fit_scale(schedule, windows):
    """Balance relative error at the fastest and slowest calibration process medians."""
    windows = tuple(windows)
    if not windows or not all(math.isfinite(t) and t > 0 for t in windows):
        raise ValueError("Replay measurements must be positive and finite.")
    fast, slow = min(windows), max(windows)
    center = 2 * fast * slow / (fast + slow)
    baseline = schedule(1.0)
    low, high = 0.0, 1.0
    floor = schedule(low)
    if floor >= center or floor >= baseline:
        raise ValueError("The measured replay cannot be isolated from the fixed critical path.")
    while schedule(high) < center:
        high *= 2
        if high > 1024:
            raise ValueError("No exposed replay work reaches the calibration window.")
    for _ in range(18):
        mid = (low + high) / 2
        if schedule(mid) < center:
            low = mid
        else:
            high = mid
    return dict(factor=(low + high) / 2, raw_ms=baseline, center_ms=center, fixed_ms=floor)


def fit_replay(model, roots):
    """Fit each covered implementation only on common prompt, step and geometry observations."""
    runs = {root.name: process_windows(root) for root in roots}
    result = {}
    for dispatch in sorted(set.intersection(*(set(run) for run in runs.values()))):
        if "scope" in model.bank and dispatch not in model.bank["scope"]:
            continue
        points = set.intersection(*(set(run[dispatch]) for run in runs.values()))
        if not points:
            continue
        groups = defaultdict(list)
        for point in sorted(points):
            graph, _ = model._priced_nodes(point[-1])
            groups[graph.key].append(point)
        for key, group in groups.items():
            x = sorted(p[-1] for p in group)[len(group) // 2]
            graph, values = model._priced_nodes(x)
            keys = replay_keys(graph, model.labels)
            if not keys:
                continue
            offsets = model._submission_offsets(x, graph, "repeated")

            def schedule(factor):
                adjusted = values.copy()
                apply_replay(adjusted, keys, factor)
                return max(model._scheduled_ranks(graph, adjusted, offsets))

            windows = {name: median(run[dispatch][p] for p in group) for name, run in runs.items()}
            fit = fit_scale(schedule, windows.values())
            result.setdefault(dispatch, {})[key] = dict(
                **fit, process_ms=windows, common_steps=len(group), anchor=list(x), prices=len(keys)
            )
    return result


def independent_windows(roots, domain):
    """Preserve independent clean process medians without joining dissimilar request IDs."""
    from srl.cost.graph.evidence import digest

    from .capture import input_ids, inventory

    runs = defaultdict(list)
    prompts = set()
    seen = set()
    for root in roots:
        record = inventory(root)
        if record["domain"] != domain or any(
            record.get(k)
            for k in ("sampled", "sampled_routes", "outer_trace", "submission_probe", "calibration_waves")
        ):
            raise ValueError("Replay calibration requires independent clean runs on this deployment.")
        ids = input_ids(record)
        widths = sorted({len(c["requests"]) for c in record["calls"]})
        windows = process_windows(root)
        samples = {d: sorted((x, v) for (_, _, x), v in points.items()) for d, points in windows.items()}
        source = digest([sorted(ids), samples])
        if source in seen:
            raise ValueError("Duplicate replay calibration run.")
        seen.add(source)
        prompts.update(ids)
        for dispatch, rows in samples.items():
            if not rows:
                continue
            if any(not math.isfinite(ms) or ms <= 0 for _, ms in rows):
                raise ValueError("Invalid clean replay observation.")
            runs[dispatch].append(
                dict(
                    source=source,
                    steps=len(rows),
                    widths=widths,
                    median_ms=median(v for _, v in rows),
                    anchor=list(rows[len(rows) // 2][0]),
                )
            )
    if roots and not runs:
        raise ValueError("No independent repeated FULL decode observations.")
    return dict(runs=dict(runs), prompts=sorted(prompts))


def _replay_clock(model, record, keys, previous):
    """Evaluate each process at its own calibrated KV geometry, including fixed dependencies."""
    x = tuple(record["anchor"])
    graph, values = model._priced_nodes(x)
    offsets = model._submission_offsets(x, graph, "repeated")
    apply_replay(values, keys, 1.0 / previous)

    @lru_cache(maxsize=128)
    def clock(factor):
        adjusted = values.copy()
        apply_replay(adjusted, keys, factor)
        return max(model._scheduled_ranks(graph, adjusted, offsets))

    return clock


def _validate_replay(clocks, windows, previous):
    """Balance the extreme relative errors and test each process outside its own fit."""
    indices = range(len(windows))

    def fit(exclude=None):
        def midpoint(factor):
            ratios = [clocks[i](factor) / windows[i] for i in indices if i != exclude]
            return (min(ratios) + max(ratios)) / 2

        if midpoint(0.0) >= min(1.0, midpoint(1.0)):
            return None
        return fit_scale(midpoint, [1.0])["factor"]

    prior = [abs(clock(previous) / t - 1) for clock, t in zip(clocks, windows, strict=True)]
    held_out = []
    for i in indices:
        factor = fit(exclude=i)
        if factor is None:
            return None, dict(decision="fixed_path")
        held_out.append(abs(clocks[i](factor) / windows[i] - 1))
    report = dict(prior_relative=prior, held_out_relative=held_out)
    # A frequently observed engine speed must not hide a large error on a slower or faster process.
    if (max(held_out), mean(held_out)) >= (max(prior), mean(prior)):
        return None, dict(report, decision="keep_panel")
    factor = fit()
    return factor, dict(report, decision="refit" if factor is not None else "fixed_path")


def refine_replay(model, measurements):
    """Replace a replay price only with independent support for the same implementation."""
    result, decisions = {}, {}
    for dispatch, records in measurements["runs"].items():
        variants = model.bank["variants"].get(dispatch, ())
        if len({key for _, key in variants}) != 1:
            continue
        key = variants[0][1]
        keys = model.replay_keys(key)
        if not keys:
            continue
        valid = [r for r in records if r["steps"] >= 8]
        complete = [r for r in valid if r["anchor"][3] in r["widths"]]
        valid = sorted(complete or valid, key=lambda r: r["anchor"])
        sources = [r["source"] for r in valid]
        if len(set(sources)) != len(sources):
            raise ValueError("Duplicate replay calibration process.")
        decisions[dispatch] = dict(sources=sources, graph=key)
        if len(valid) < 3:
            decisions[dispatch]["decision"] = "insufficient_processes"
            continue
        previous = model.body.get("replay", {}).get(dispatch, {}).get(key, {}).get("factor", 1.0)
        clocks = [_replay_clock(model, r, keys, previous) for r in valid]
        windows = [r["median_ms"] for r in valid]
        factor, report = _validate_replay(clocks, windows, previous)
        decisions[dispatch].update(report, prior_factor=previous)
        if factor is None:
            continue
        i = len(valid) // 2
        result[dispatch] = {
            key: dict(
                factor=factor,
                raw_ms=clocks[i](1.0),
                center_ms=clocks[i](factor),
                fixed_ms=clocks[i](0.0),
                anchor=list(valid[i]["anchor"]),
                prices=len(keys),
                support_ms=[min(windows), max(windows)],
                minimax_relative=max(abs(c(factor) / t - 1) for c, t in zip(clocks, windows, strict=True)),
                sources=sources,
            )
        }
    return result, decisions
