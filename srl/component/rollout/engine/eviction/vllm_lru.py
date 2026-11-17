"""vLLM's own eviction order: the resident at the back of the running queue pays."""

from __future__ import annotations

from ..request import Request
from .strategy import register_eviction


@register_eviction("vllm_lru")
class VllmLru:
    """Evicts the last resident in the running queue, as vLLM's FCFS scheduler does.

    vLLM preempts with `self.running.pop()`
    (`vllm/v1/core/sched/scheduler.py`, the non-PRIORITY branch), which is a
    positional rule: whichever request sits at the back of the queue. Ordering
    by arrival time reproduces that only while the queue has never been
    reordered. It does get reordered: a preempted request is pushed to the
    front of the waiting queue and, when re-admitted, appended to the back of
    `running`, so from then on arrival order and queue position disagree.

    `candidates` arrives in the engine's own running order with the request it
    must protect already removed, so the back element is what `running.pop()`
    would have returned.
    """

    name = "vllm_lru"

    def select(self, candidates: list[Request], now: float) -> Request | None:
        return candidates[-1]
