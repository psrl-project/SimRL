"""The face both rollout engines present, and the one place a fleet is built.

There are two implementations of a rollout instance -- `PythonRolloutInstance`
and the pybind `CppRolloutInstance` -- and every caller outside this package is
written against whichever one it happens to hold. `RolloutBackend` writes that
shared face down, so "what the C++ engine must implement" stops being something
you can only learn by running `examples/analysis/diff_backends.py` and watching
it disagree.

Structural (`Protocol`) rather than an ABC on purpose: `CppRolloutInstance` is a
pybind type and cannot inherit a Python base class. `@runtime_checkable` so a
test can assert both engines satisfy it, which catches a member renamed on one
side only -- in seconds, instead of thirteen minutes into a full test run.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, ClassVar, Protocol, runtime_checkable

from ..base import Component, QueueEntry
from .engine import ComponentKind, EngineEvent, InstanceLoad, PythonRolloutInstance, Request, StepStat
from .engine.eviction import build_eviction
from .engine.eviction.strategy import EVICTION_REGISTRY
from .router.strategy import STRATEGY_REGISTRY

if TYPE_CHECKING:
    from ...cost.rollout import RolloutCostModel
    from ...simulator.config import SimConfig

BACKENDS = ("auto", "native", "cpp")
"""Accepted `backend=` values. "auto" resolves to one of the other two."""


@runtime_checkable
class RolloutBackend(Protocol):
    """One simulated inference engine, in either implementation.

    Two members are deliberately *not* here, because they exist on one side
    only and are not part of the contract:

    - `run_until`, Python only. A loop around `advance_to` for callers outside
      the engine driver, which the C++ side never needed.
    - `set_eviction`, C++ only. The Python engine takes its eviction strategy as
      a constructor argument; the C++ constructor cannot, so it is attached
      afterward. That asymmetry belongs to construction, and
      `build_rollout_fleet` is where it is hidden.
    """

    # --- identity and fixed capacity ---
    instance_id: int
    kv_blocks: int
    block_size: int
    tp: int

    # --- queue advancement (see `engine/instance.py` for the real contract) ---
    t_local: float
    """How far this instance alone has been simulated, which is not the global
    clock: a speculative event has already moved it."""

    @property
    def has_speculation(self) -> bool: ...

    def advance_one_event(self, version: int) -> EngineEvent | None: ...

    def advance_iterations(
        self,
        version: int,
        batch_until: tuple[float, ComponentKind, int] | None = None,
    ) -> tuple[EngineEvent | None, int, float, int]: ...

    def advance_to(
        self,
        t_limit: float,
        version: int,
        max_steps: int = ...,
    ) -> tuple[list[Request], bool]: ...

    def commit_last_event(self) -> None: ...

    def undo_last_event(self) -> None: ...

    # --- admission and placement ---
    waiting: list[Request]
    running: list[Request]

    @property
    def n_active(self) -> int: ...

    @property
    def n_waiting(self) -> int: ...

    @property
    def n_running(self) -> int: ...

    def add_request(self, req: Request, t: float) -> bool: ...

    def get_load(self) -> InstanceLoad: ...

    def blocks_used(self) -> int: ...

    def free_blocks(self) -> int: ...

    def committed_blocks(self) -> int: ...

    def peek_hit_tokens(self, req: Request) -> int: ...

    def step_time_delta(self, req: Request) -> float: ...

    # --- removing work ---
    def cancel(
        self,
        reqs: list[Request],
        keep_tokens: bool = ...,
        requeue: bool = ...,
    ) -> list[Request]: ...

    def abort_all(self, requeue: bool = ...) -> list[Request]: ...

    # --- telemetry ---
    completed: list[Request]
    step_stats: list[StepStat]

    @property
    def n_step_stats(self) -> int: ...

    def step_stats_since(self, start: int) -> list[StepStat]: ...


NO_BATCH_BOUND: QueueEntry = (math.inf, ComponentKind.ROLLOUT_INSTANCE, 0)
"""The bound meaning "nobody else has a pending event, so run on freely".

Deliberately not `None`: to `advance_iterations` that means "do not batch at
all", and an empty queue is exactly the moment batching is free. Collapsing the
two would silently give up the fast path when it costs nothing.
"""


def queue_top(queue: list[QueueEntry]) -> QueueEntry:
    """Whatever is nearest-pending in the shared queue right now, of any kind.

    Correct as the bound for whichever component is currently producing its next
    event: that component's own entry was already popped this loop iteration, so
    everything left in `queue` is legitimately "someone else". `heapq`'s own
    invariant guarantees `queue[0]` is the minimum, so no scan is needed. This
    single value is also what bounds a run of iterations against training's
    deadline, since `TrainingSystem.start(step)` is what put that deadline in
    the queue, carried on the `TrainingStep`'s own `deadline` field.

    An empty queue yields `NO_BATCH_BOUND` rather than `None`, for the reason
    that constant documents.
    """
    return queue[0] if queue else NO_BATCH_BOUND


class RolloutComponent(Component):
    """One rollout instance's seat in the shared event queue.

    Separate from the engine rather than folded into it, because the two have
    different audiences: the router, the forecast and telemetry all want the
    29-member `RolloutBackend` face, while the queue wants four methods. A
    single class would have to forward `add_request`, `get_load`, `free_blocks`
    and the rest to satisfy callers that have nothing to do with the queue.

    What this layer adds over the engine is idempotence. `advance_one_event`
    advances every time it is called, which is right for the engine and wrong
    for a queue participant: the loop re-asks components it did not invalidate.
    So the produced event is remembered here, and only `commit` or `rollback`
    clears it.
    """

    kind: ClassVar[ComponentKind] = ComponentKind.ROLLOUT_INSTANCE

    def __init__(self, backend: RolloutBackend, *, batches_iterations: bool):
        self.backend = backend
        self.cid = backend.instance_id
        self.batches_iterations = batches_iterations
        """Whether `speculate` may commit a run of iterations rather than
        stopping at the first.

        Batching reproduces every committed state and written row except the
        per-event occupancy sample, so it is enabled only where neither
        `instance/*` nor `instance_detail/*` is written. Fixed for the run: it
        is a property of what is being logged, not of the current state.
        """
        self._event: EngineEvent | None = None
        self.batched_through: float | None = None
        """The time of the last iteration `speculate` committed on its own, or
        None if it committed none.

        Read right after the call. A batching `speculate` moves this instance
        past events the driver never sees, so the global clock and telemetry
        have to be told how far.
        """
        self.batched_stats = 0
        """`step_stats` length excluding the undecided event's own trailing row,
        valid when `batched_through` is set. Telemetry must not publish that
        row: it belongs to an event nobody has accepted yet."""

    @property
    def has_speculation(self) -> bool:
        return self.backend.has_speculation

    def speculate(self, version: int, bound: QueueEntry | None = None) -> EngineEvent | None:
        if self._event is not None:
            return self._event
        self.batched_through = None
        if self.backend.n_active == 0:
            # `n_active` rather than `waiting`/`running`, which build a whole
            # Python list per read on the C++ backend.
            return None
        event, n_committed, t_committed, n_stats = self.backend.advance_iterations(
            version,
            batch_until=bound if self.batches_iterations else None,
        )
        if n_committed:
            self.batched_through = t_committed
            self.batched_stats = n_stats
        self._event = event
        return event

    def commit(self) -> None:
        self.backend.commit_last_event()
        self._event = None
        return None

    def rollback(self) -> None:
        self.backend.undo_last_event()
        self._event = None


def python_engine_only_components(cfg: SimConfig) -> list[str]:
    """Names of the configured router strategy, eviction, and fleet shape that need the Python
    engine."""
    registered = (
        (STRATEGY_REGISTRY, cfg.routing_strategy),
        (EVICTION_REGISTRY, cfg.eviction_strategy),
    )
    names = [
        name
        for registry, name in registered
        if getattr(registry.get(name), "python_engine_only", False)
    ]
    if cfg.elastic is not None and cfg.elastic.multi_tp:
        # A multi-TP elastic run pre-builds one PythonRolloutInstance per slot and reshapes the
        # awake subset with Python-side abort/requeue bookkeeping; the C++ engine has no
        # equivalent.
        names.append("elastic_tp")
    return names


def _cpp_request_class() -> type:
    """Return the CppRequest class for use as a Request factory."""
    from srl._engine_cpp import CppRequest

    return CppRequest


def _make_cpp_cost(py_cost: RolloutCostModel):
    """
    Wrap a Python cost model so the C++ engine can call it.

    Select the request schedule or scalar interface once per fleet. Aggregate
    models that publish `cpp_term_spec` only cross into Python on a cache miss.
    """
    from srl._engine_cpp import PyScheduledCostModel, PyWrappedCostModel
    from srl.cost.rollout import ScheduledCostModel

    if isinstance(py_cost, ScheduledCostModel):
        return PyScheduledCostModel(py_cost)
    return PyWrappedCostModel(py_cost)


def _make_cpp_instance(cpp_cost, cfg: SimConfig, instance_id: int, tp: int = 1):
    """Build a CppRolloutInstance with the same parameters as the Python path."""
    from srl._engine_cpp import CppRolloutInstance

    inst = CppRolloutInstance(
        cost=cpp_cost,
        token_budget=cfg.token_budget,
        kv_blocks=cfg.kv_blocks,
        block_size=cfg.block_size,
        max_running=-1 if cfg.max_concurrent is None else cfg.max_concurrent,
        max_concurrency=-1 if cfg.max_concurrency is None else cfg.max_concurrency,
        instance_id=instance_id,
        tp=tp,
        reject_if_kv_full=cfg.reject_if_kv_full,
        reject_if_waiting=cfg.reject_if_waiting,
        reject_if_running_full=cfg.reject_if_running_full,
        enable_prefix_caching=cfg.enable_prefix_caching,
        mamba_cache_mode=cfg.mamba_cache_mode,
        scheduling_policy=cfg.scheduling_policy,
    )
    # The same strategy object the native path builds, so both engines consult one `select`.
    inst.set_eviction(build_eviction(cfg.eviction_strategy))
    return inst


def build_rollout_fleet(
    cfg: SimConfig,
    rollout_cost: RolloutCostModel,
    backend: str,
) -> tuple[list[RolloutBackend], type, str]:
    """Build `cfg.n_instances` engines on the requested backend.

    Returns:
        The fleet, the `Request` class that backend's requests must be built
        with, and which backend was actually used ("auto" resolved).

    The fleet is empty for a multi-TP elastic run: the elastic builder builds every slot's
    instance itself, and it can only do so once the coordinator and router exist, so building
    a placeholder fleet here would cost a full construction pass for nothing.
    """
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}. Available: {list(BACKENDS)}.")
    python_only = python_engine_only_components(cfg)
    if backend == "cpp" and python_only:
        raise ValueError(
            f"{', '.join(python_only)} need Python request state the C++ engine does not "
            "carry. Use backend 'native' or 'auto'."
        )
    if backend == "auto":
        try:
            from srl._engine_cpp import CppRolloutInstance  # noqa: F401

            backend = "native" if python_only else "cpp"
        except ImportError:
            backend = "native"

    instances: list[RolloutBackend] = []
    # The TP degree this fleet runs at. It comes from the cost model because that
    # is where the deployment's parallelism is configured; the instance-level
    # default of 1 is only a placeholder and would mislabel every TP2 replica in
    # the instance-load plot.
    tp = int(getattr(getattr(rollout_cost, "parallelism", None), "tp", 1) or 1)
    if backend == "cpp":
        cpp_cost = _make_cpp_cost(rollout_cost)
        for i in range(cfg.n_instances):
            instances.append(_make_cpp_instance(cpp_cost, cfg, instance_id=i, tp=tp))
        return instances, _cpp_request_class(), backend

    if not (cfg.elastic is not None and cfg.elastic.multi_tp):
        for i in range(cfg.n_instances):
            instances.append(
                PythonRolloutInstance(
                    rollout_cost,
                    token_budget=cfg.token_budget,
                    kv_blocks=cfg.kv_blocks,
                    block_size=cfg.block_size,
                    max_running=cfg.max_concurrent,
                    max_concurrency=cfg.max_concurrency,
                    instance_id=i,
                    tp=tp,
                    reject_if_kv_full=cfg.reject_if_kv_full,
                    reject_if_waiting=cfg.reject_if_waiting,
                    reject_if_running_full=cfg.reject_if_running_full,
                    enable_prefix_caching=cfg.enable_prefix_caching,
                    mamba_cache_mode=cfg.mamba_cache_mode,
                    eviction=build_eviction(cfg.eviction_strategy),
                    scheduling_policy=cfg.scheduling_policy,
                )
            )
    return instances, Request, backend
