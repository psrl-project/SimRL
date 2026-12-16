"""The values that identify one finished run. A re-run that does not reproduce them describes another run."""

from __future__ import annotations

import statistics

GATED_KEYS = (
    "span",
    "consumed_tokens",
    "consumed_groups",
    "tokens_per_group",
    "mean_concurrency",
    "peak_concurrency",
    "preemptions",
    "versions_done",
    "dropped",
)


def concurrency(sim, n_instances: int) -> tuple[float, int]:
    """
    Return mean and peak concurrent requests per instance.

    Args:
        sim: A finished `Simulator`.
        n_instances (int): Instances to sweep over.

    Returns:
        tuple[float, int]: Mean of the per-instance averages, and the fleet peak.
    """
    spans: dict[int, list[tuple[float, float]]] = {}
    for req in sim.inv.consumed:
        if req.complete_time is None:
            continue
        spans.setdefault(req.instance_id, []).append((req.admit_time, req.complete_time))

    means: list[float] = []
    peak = 0
    for instance_id in range(n_instances):
        events: list[tuple[float, int]] = []
        for start, end in spans.get(instance_id, ()):
            events.append((start, 1))
            events.append((end, -1))
        if not events:
            means.append(0.0)
            continue
        events.sort()
        current = area = 0
        previous = events[0][0]
        for time, delta in events:
            area += current * (time - previous)
            current += delta
            peak = max(peak, current)
            previous = time
        span = events[-1][0] - events[0][0]
        means.append(area / span if span else 0.0)
    return statistics.mean(means), peak


def gated_values(sim, result, n_instances: int) -> dict[str, float | int]:
    """
    Measure the gated values of a finished run.

    Args:
        sim: A finished `Simulator`.
        result (SimResult): What `sim.run()` returned.
        n_instances (int): Instances the run used.

    Returns:
        dict: One value per `GATED_KEYS` entry, in that order.
    """
    tokens = sum(req.generated for req in sim.inv.consumed)
    groups = len({req.group_id for req in sim.inv.consumed})
    mean_conc, peak_conc = concurrency(sim, n_instances)
    return {
        "span": result.sim_time,
        "consumed_tokens": tokens,
        "consumed_groups": groups,
        "tokens_per_group": tokens / groups if groups else float("nan"),
        "mean_concurrency": mean_conc,
        "peak_concurrency": peak_conc,
        "preemptions": sum(req.num_preemptions for req in sim.inv.consumed),
        "versions_done": result.versions_done,
        "dropped": len(result.dropped),
    }
