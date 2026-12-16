"""Run an independent-point grid across worker processes instead of one process in a loop.

A grid of `build(spec) -> Simulator; sim.run()` points (the `cadence_lanes.py`/
`sky_swe_9b_tp_sweep.py` shape) has zero cross-point dependency, but the established pattern is a
plain `for point in grid: ...` loop in one process. On a heavy real-engine workload that burns real
wall clock for no reason: a 12-point, ~2-hour sweep used exactly one of this host's 384 cores the
whole time.

Default concurrency is deliberately NOT `os.cpu_count()`. Three reasons:
  - Every worker process re-loads its own copy of whatever `build()` pulls in (e.g. a
    `KernelDatabase`'s parquet tables), since an `lru_cache` inside one driver module does not
    cross a process boundary. More workers means more redundant shared-filesystem reads and RAM,
    not just more parallelism.
  - This host is shared with other tenants (other sessions' GPU jobs, ray processes, concurrent
    edits to this same checkout have all been observed firsthand in this project). Grabbing a large
    slice of cores just because the box is big is not the same discipline this project already
    applies to picking a GPU, and should not be different for CPUs.
  - `workflow/_shared/lessons.md` (2026-10-20) already records a transient `ModuleNotFoundError`
    when two `ProcessPoolExecutor` sweeps import the same editable install at the same moment.
    Starting many workers at once makes that race more likely, not less; see `_submit_staggered`.

Call `run_grid` from a driver's own `__main__`. It does not replace `build()`/`_run_point()`;
pass those in.
"""

from __future__ import annotations

import math
import os
import random
import time
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import TypeVar

T = TypeVar("T")

HARD_CAP = 8
"""Never exceed this many workers by default, regardless of core count. Raise explicitly (and
only after checking `uptime`) for a grid of unusually light points (e.g. no kernel-table load)."""

STAGGER_S = 1.5
"""Delay between successive worker starts, to avoid every worker hitting the editable-install
import path in the same instant (the contention `workflow/_shared/lessons.md` 2026-10-20
describes)."""


def default_workers(n_points: int, *, hard_cap: int = HARD_CAP) -> int:
    """Pick a conservative worker count for a grid of `n_points` independent points.

    `available = cpu_count - ceil(1-minute load average)` approximates currently-idle cores; the
    result is also capped at `n_points` (no point running more workers than there is work) and at
    `hard_cap`. Never returns less than 1.
    """
    cpu_count = os.cpu_count() or 1
    try:
        load1, _, _ = os.getloadavg()
    except OSError:
        load1 = 0.0
    available = max(1, cpu_count - math.ceil(load1))
    return max(1, min(n_points, hard_cap, available))


def run_grid(
    fn: Callable[[T], dict],
    specs: Iterable[T],
    *,
    max_workers: int | None = None,
    on_result: Callable[[dict], None] | None = None,
    retries: int = 1,
) -> list[dict]:
    """Run `fn(spec)` for every `spec` in `specs` across worker processes.

    Args:
        fn: A top-level, picklable function (e.g. a driver's `_run_point`). Must return a dict.
        specs: The points to run. `len(specs)` must work (pass a list, not a generator).
        max_workers: Worker count. `None` picks `default_workers(len(specs))`.
        on_result: Called with each row as soon as it completes, in COMPLETION order (not input
            order), so a driver can write a partial `summary.json` after every point the way the
            existing serial loops already do -- a crash on point 11 of 12 must not lose 1-10.
        retries: Re-submit a job this many times if it raises `ModuleNotFoundError` (the known
            transient editable-install race), waiting a short random jitter before each retry.
            Any other exception propagates immediately; a grid point crashing because the
            workload itself is broken should not be silently retried.

    Returns:
        list[dict]: One row per spec, in COMPLETION order.
    """
    specs = list(specs)
    workers = max_workers if max_workers is not None else default_workers(len(specs))

    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {}
        remaining = list(specs)
        # Stagger submission so the first `workers` jobs do not all import at the same instant.
        while remaining and len(pending) < workers:
            spec = remaining.pop(0)
            pending[pool.submit(_run_with_retry, fn, spec, retries)] = spec
            if remaining:
                time.sleep(STAGGER_S)

        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                del pending[future]
                row = future.result()  # re-raises on unretried failure
                rows.append(row)
                if on_result is not None:
                    on_result(row)
                if remaining:
                    spec = remaining.pop(0)
                    pending[pool.submit(_run_with_retry, fn, spec, retries)] = spec
    return rows


def _run_with_retry(fn: Callable[[T], dict], spec: T, retries: int) -> dict:
    attempt = 0
    while True:
        try:
            return fn(spec)
        except ModuleNotFoundError:
            if attempt >= retries:
                raise
            attempt += 1
            time.sleep(random.uniform(0.5, 2.0))
