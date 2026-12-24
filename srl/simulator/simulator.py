"""The simulation driver: rollout generation interleaved with training.

This module provides the Simulator class that orchestrates the full RL
training loop using the event-driven architecture. It mirrors the sim_staleness
driver but with the multi-instance event coordinator infrastructure.
"""

from __future__ import annotations

import heapq
import math
import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING, get_args

from tqdm import tqdm

from ..component.agent import AgentEventKind, AgentProxy, Trajectory, remaining_generation
from ..component.agent.session import (
    SESSION_RUNNING,
    STATUS_GENERATE,
    InstanceCapacity,
    SessionInfo,
    build_session_scheduler,
)
from ..component.base import Component, QueueEntry
from ..component.coordinator import (
    Assignment,
    Coordinator,
    Lifecycle,
    Placement,
    ResourceTable,
    Role,
    RoleKind,
    Transition,
    slot_degrees_assignment,
    static_assignment,
)
from ..component.recompute.cost import FixedRecomputeCost, RecomputeCostModel
from ..component.rollout.backend import (
    RolloutBackend,
    RolloutComponent,
    build_rollout_fleet,
    queue_top,
)
from ..component.rollout.engine import ComponentKind, EngineEvent, Request
from ..component.rollout.router import AdmissionGate, Router, SortKey, build_strategy
from ..component.sync.cost import FixedSyncCost, SyncCostModel
from ..component.training import TrainingStep, TrainingSystem
from ..cost.rollout import RolloutCostModel
from ..cost.training import (
    FixedTrainingLatency,
    FixedTrainingMemory,
    TrainingCostEstimate,
    TrainingCostModel,
    TrainingParallelism,
    TrainingWorkload,
)
from ..policy.base import Cancel, CancelAction, CompleteAction, PauseMode, SimState, StalenessPolicy
from ..policy.ledger import GroupLedger
from ..telemetry.probe import HOOKS
from ..telemetry.store import JsonlStore
from ..telemetry.writer import SimTelemetry
from .breakpoint import Pause
from .config import (
    EngineTimeStats,
    RouteDecisionStats,
    SimConfig,
    SimResult,
    clip_agentic_trajectory,
    clip_total_length,
)
from .inventory import Inventory
from .runtime import SchedulingRuntime

if TYPE_CHECKING:
    pass

_PAUSE_ENTRY_ID = 0
"""The id slot of the bound a pause target imposes on a run of iterations. Paired with
`ComponentKind.COORDINATOR`, the highest kind, so the bound admits every event at the target itself.
The id slot is never reached, because the kind alone orders the bound against every rollout instance."""


@dataclass(frozen=True)
class _Resume:
    """What a round had decided when `run_until` paused it inside the engine loop.

    Attributes:
        had_batch: Whether the round started a training step before the engine ran.
        before: The livelock snapshot the round took before the engine ran.
    """

    had_batch: bool
    before: tuple[float, int, int, int]


@dataclass(frozen=True)
class _PendingStep:
    """A consumed batch waiting for training's GPUs to wake before it can be priced.

    Held here rather than on the training component because the step does not exist yet:
    its duration depends on the batch, but its start time is the coordinator's to decide.
    """

    batch: list[Request]
    taken_at: float
    dropped_before: int
    n_interrupted: int
    interrupted_reprefill_tokens: int


def _drop_entries(queue: list[QueueEntry], kind: ComponentKind) -> None:
    """Remove every entry belonging to `kind`, restoring the heap.

    The shared queue holds at most one entry per participant, which is what
    lets the loop treat a popped entry as live rather than re-checking it
    against the component. Keeping that true means a push which supersedes an
    existing entry has to remove it, and `heapq` cannot remove an arbitrary
    element. Rebuilding is cheap at this size: the queue never exceeds
    `n_instances + 2` entries.
    """
    kept = [entry for entry in queue if entry[1] is not kind]
    if len(kept) != len(queue):
        queue[:] = kept
        heapq.heapify(queue)


def _sticky_continue_target(
    origin_id: int | None,
    target_id: int,
    tp_by_instance: dict[int, int],
) -> int:
    """The instance a sticky resume goes to.

    Sticky keeps a resumed session on the instance it ran on, which is what preserves its
    prefix cache. A target on another tensor-parallel degree is a decision the scheduler
    priced with the re-prefill it costs, so it stands; inside one degree the session still
    returns to where it ran. An unstated degree (`0`) compares equal to itself, so a fleet
    that does not model TP stays fully sticky.
    """
    if origin_id is None:
        return target_id
    if tp_by_instance.get(origin_id, 0) != tp_by_instance.get(target_id, 0):
        return target_id
    return origin_id


class Simulator:
    """
    Single or multi-instance simulation driver.

    Runs the full RL training loop: admit -> generate -> complete ->
    select batch -> (recompute) -> train -> weight update -> abort/re-prefill.
    """

    def __init__(
        self,
        rollout_cost: RolloutCostModel,
        policy: StalenessPolicy,
        cfg: SimConfig,
        training_cost: TrainingCostModel | None = None,
        sync_cost: SyncCostModel | None = None,
        recompute_cost: RecomputeCostModel | None = None,
        store: JsonlStore | None = None,
        backend: str = "native",
        rollout_costs: dict[int, RolloutCostModel] | None = None,
    ):
        """
        Args:
            rollout_cost: The single-TP cost model used by the static `n_instances` fleet, and
                also the model `Router` uses to price a hypothetical batch in a multi-TP
                elastic run (the router has no per-degree pricing yet, so this is a
                representative placeholder in that case, not a real per-slot model).
            rollout_costs: TP degree -> cost model, required instead of `rollout_cost` building
                any instances when `cfg.elastic.multi_tp` is set. Must cover every degree in
                `cfg.elastic.tp_degrees`.
        """
        self.rollout_cost = rollout_cost
        self.policy = policy
        self.policy.validate(cfg.batch_size, cfg.group_size, cfg.n_instances)
        if cfg.max_active_trajectories and cfg.max_active_trajectories < cfg.group_size:
            raise ValueError(
                f"max_active_trajectories={cfg.max_active_trajectories} admits no complete "
                f"group: admission is atomic per group of {cfg.group_size} responses."
            )
        self.workload = cfg.workload
        self.agentic_workload = cfg.agentic_workload
        self.cfg = cfg
        self.training_cost = training_cost or TrainingCostModel(
            FixedTrainingLatency(1.0),
            FixedTrainingMemory(0),
        )
        if hasattr(self.training_cost, "for_simulation"):
            self.training_cost = self.training_cost.for_simulation()
        self._initial_training_parallelism = TrainingParallelism(
            tp=cfg.training_tp,
            pp=cfg.training_pp,
            dp=cfg.training_dp,
            cp=cfg.training_cp,
            ep=cfg.training_ep,
            pipeline_layout=cfg.training_pipeline_layout,
        )
        """Only the first assignment is built from this. Afterwards `training_parallelism` reads the live one."""
        self.sync_cost = sync_cost or FixedSyncCost(cfg.sync_time)
        # No recompute model means no log-prob pass is charged. A real PPO/GRPO
        # loop always has one, so an aligned run must pass one explicitly.
        self.recompute_cost = recompute_cost or FixedRecomputeCost(0.0)

        self.instances: list[RolloutBackend]
        """The rollout fleet, in whichever engine implementation `backend` resolved to.

        Empty while `cfg.elastic.multi_tp` is set, until the elastic slot builder replaces it
        below.
        """
        self.instances, self._Request, self._backend = build_rollout_fleet(
            cfg, rollout_cost, backend
        )

        # The lifecycle authority. Built before the router so the router reads routability
        # from it instead of keeping a second copy of the awake set.
        table, assignment = self._build_pod_table(cfg)
        self.coordinator = Coordinator(
            table,
            assignment,
            cfg.lifecycle_cost,
            self._initial_awake(cfg, assignment),
        )
        self._pending_step: _PendingStep | None = None
        """A consumed batch waiting for training's GPUs to wake, if they had to."""
        self._last_publish_t: float = 0.0
        """When the weights were last published. An elastic plan is cheapest to act on at a
        publish, so the planner sees how long ago the last one was."""
        self._slept_for_training: frozenset[Role] = frozenset()
        """Rollout resources this step put to sleep, so the publish wakes exactly them back."""
        self._woke_training: bool = False
        """Whether this step had to wake training. A disaggregated step never does, so its
        publish must leave training alone instead of sleeping it with the batch."""

        self.router = Router(
            strategy=build_strategy(cfg.routing_strategy, **cfg.routing_strategy_args),
            instances=self.instances,
            routable=self.coordinator.is_routable,
            gate=AdmissionGate(
                max_concurrent_seqs_per_instance=cfg.max_concurrent_seqs_per_instance,
                reject_on_waiting=cfg.router_reject_on_waiting,
                reject_preempted_on_waiting=cfg.router_reject_preempted_on_waiting,
            ),
            sort_key=SortKey(cfg.router_sort_key),
            queue_window=cfg.router_queue_window,
            enable_group_sticky=cfg.enable_group_sticky,
            enable_trajectory_sticky=cfg.enable_trajectory_sticky,
            max_waiting_after_preempt=cfg.max_waiting_after_preempt,
            # The Python model even on the C++ backend, which holds a translated
            # copy and exposes no handle to it. A strategy pricing a hypothetical
            # batch must reach the same coefficients the engine runs on.
            cost_model=rollout_cost,
        )

        validate_gate = getattr(self.router.strategy, "validate_gate", None)
        if callable(validate_gate):
            # A strategy whose algorithm assumes a gate is disabled refuses to
            # run behind one, rather than silently measuring a different policy.
            validate_gate(self.router.gate)

        self._multi_tp = cfg.elastic is not None and cfg.elastic.multi_tp
        """Whether this run pre-builds a slot catalogue and may reshape the awake subset."""
        if self._multi_tp:
            from .elastic.fleet import build_slot_instances

            if rollout_costs is None:
                raise ValueError("A multi-TP elastic run requires Simulator(rollout_costs=...).")
            missing = sorted(set(cfg.elastic.tp_degrees) - set(rollout_costs))
            if missing:
                raise ValueError(f"elastic tp_degrees uses TP {missing} but rollout_costs has no model for it.")
            self.instances = build_slot_instances(
                self.coordinator, rollout_costs, cfg.elastic.kv_blocks_per_tp, cfg
            )
            self.router.instances = self.instances

        self._elastic_planner = None
        if cfg.elastic is not None and cfg.elastic.enabled:
            from .elastic import build_elastic_planner

            self._elastic_planner = build_elastic_planner(
                cfg.elastic.planner, **cfg.elastic.planner_args
            )

        self._check_claims()

        bind_runtime = getattr(self.router.strategy, "bind_runtime", None)
        if callable(bind_runtime):
            bind_runtime(SchedulingRuntime(self))

        self.t: float = 0.0
        self.train_version: int = 0
        self.rollout_version: int = 0
        self.next_rid: int = 0
        self.next_group_id: int = 0
        self._idle_rounds = 0
        """The livelock counter of `_run_rounds`, an attribute so it survives a pause."""
        self._pause_target: float = math.inf
        """The time `run_until` wants the run to stop at."""
        self._agent_floor: float | None = None
        """The earliest instant a future agent row can carry, set by a pause return.

        At a pause this is the engine's queue top, and `run_until` flushes agent rows at
        or before it. Rows stamped between that floor and the reported `Pause.t` stay
        buffered, so a caller that needs coverage up to the pause time must either not
        close the store there or rely on the exit flush.
        """
        self._resume: _Resume | None = None
        """Set while `run_until` has paused inside the engine loop, until the next call resumes there."""
        self._paused_at: float = 0.0
        """The time a pause inside the engine loop reported, and zero otherwise.

        It is `max(self.t, self._pause_target)`, the reported pause time. `self.t` is not
        moved to it, so `run_until` reads `max(self.t, self._paused_at)` as the current time.
        A resume clears it, which keeps a continued run's state equal to an uninterrupted one's.
        """
        self._settled: bool = True
        """Whether the last `run_until` returned instead of raising mid-round.

        `run_until` clears this before it starts a round and only sets it back on a
        path that actually reaches a `Pause` or a `SimResult`. An exception raised
        out of `_run_rounds` therefore leaves it `False`, which `_require_settled`
        reads to refuse a breakpoint taken on a simulator that never finished its
        round.
        """
        # A flow limit on dataset ingress, not a staleness bound. See `_stage`.
        self._ingress_group_credits = 0
        self._ingress_granted = 0
        self._ingress_cap = cfg.n_versions * cfg.batch_size if cfg.ingress_lifetime_cap else math.inf
        self._grant_ingress_credits(cfg.ingress_window_groups or self._default_ingress_groups(cfg))
        self.inv = Inventory(group_size=cfg.group_size)
        """Where every response is, between the dataset and a training batch.

        The six containers and the transitions between them (`inventory.py`).
        This class keeps the orchestration those transitions sit inside -- the
        policy calls, the telemetry, the router and instance work -- because
        that is what needs fifteen collaborators while the container moves need
        none.
        """
        self.training_system = TrainingSystem()
        """The training-layer participant in `_run_engine`'s shared event queue.
        Idle (contributes nothing) until a `deadline=...` call starts it."""
        session_scheduler = build_session_scheduler(cfg.session_scheduler, **cfg.session_scheduler_args)
        self.agent_proxy = AgentProxy(scheduler=session_scheduler)
        """The agent-layer participant in `_run_engine`'s shared event queue.
        Owns every `Trajectory` currently parked for a simulated tool call --
        always a subset of `self.inv.trajectories`, never the other way around.
        Also the session router for `session_scheduler`'s hang/continue policy."""
        self._session_tick_interval_s = session_scheduler.check_interval_in_ms / 1000.0
        if self._session_tick_interval_s > 0:
            self.agent_proxy.arm_tick(self._session_tick_interval_s)
        self._session_hangs = 0
        self._session_continues = 0
        self._tool_returns = 0
        self._route_decision_totals = {
            "decisions": 0,
            "imbalanced": 0,
            "imbalanced_tokens_lost": 0.0,
            "scored": 0,
            "scored_gated_fallback": 0,
            "scored_gated_fallback_tokens_lost": 0.0,
            "no_score_fallback": 0,
            "refused": 0,
        }
        """Running tally folded into a `RouteDecisionStats` at `_result()`.
        Keys match `RouteDecisionStats`'s fields exactly, so building the
        dataclass is `RouteDecisionStats(**self._route_decision_totals)`."""

        self.train_timestamps: list[tuple[float, float]] = []
        self.train_peak_memory_bytes: list[int] = []
        self._ledger = GroupLedger()
        self._training_end: float | None = None
        """Absolute time the in-progress training step publishes, `None` while idle.

        Set in `_start_training`, cleared in `_finish_training`. Read by
        `SchedulingRuntime.train_state` for a strategy forecasting the training pipeline.
        """

        # `cfg.telemetry_level="off"` writes nothing even if a `store` was
        # passed in. See `SimTelemetry` for the stream schemas and the
        # commit-only bookkeeping (all the logging logic lives there, not
        # here, so this class only ever calls high-level telemetry methods).
        self.telemetry = SimTelemetry(store, level=cfg.telemetry_level)

        # After `self.telemetry`: whether an instance batches its iterations is a
        # property of which streams are written, which only the writer knows.
        self._rollout_components = [
            RolloutComponent(
                inst,
                batches_iterations=self.telemetry.instance_stream_suppressed(inst.instance_id),
            )
            for inst in self.instances
        ]
        """The fleet's seats in the shared queue, positionally aligned with
        `self.instances`.

        Two roles over one set of objects, deliberately not merged: `instances`
        is the engine face that the router, the forecast and telemetry are
        written against, and these are the queue face. The elastic slot builder
        builds each slot's instance once for the whole run (a serving switch changes only
        which are awake), so this list never has to be rebuilt.
        """
        self.components: dict[tuple[ComponentKind, int], Component] = {
            (c.kind, c.cid): c
            for c in (*self._rollout_components, self.training_system, self.agent_proxy, self.coordinator)
        }
        """Every queue participant, keyed the way a queue entry identifies one.

        The four kinds differ in what they do when their event fires, and in
        what firing must take back. They do not differ in how the loop asks.
        """

    @property
    def training_role(self) -> Role:
        """The training role that is serving, or the first declared one when none is awake."""
        awake = [
            role
            for role in self.coordinator.assignment.training_roles
            if role in self.coordinator.placement.roles
        ]
        if awake:
            return awake[0]
        return self.coordinator.assignment.training_roles[0]

    @property
    def training_parallelism(self) -> TrainingParallelism:
        """The width training runs at now, read off the role that is serving."""
        return self.coordinator.assignment.parallelism_of[self.training_role]

    def _build_pod_table(self, cfg: SimConfig) -> tuple[ResourceTable, Assignment]:
        """The resource budget, and the frozen catalogue every role is declared in.

        `shared_gpus` decides the overlap: none is disaggregated, the whole rollout budget is
        colocated, and anything between is hybrid.
        """
        elastic = cfg.elastic if cfg.elastic is not None and cfg.elastic.multi_tp else None
        widths = [inst.tp for inst in self.instances]
        if elastic is not None:
            if elastic.n_gpus is None:
                raise ValueError("elastic tp_degrees requires elastic.n_gpus.")
            rollout_gpus = elastic.n_gpus
            degrees = elastic.tp_degrees
        else:
            rollout_gpus = sum(widths)
            degrees = tuple(sorted(set(widths)))
        initial = self._initial_training_parallelism
        world = initial.world_size
        if cfg.shared_gpus > min(rollout_gpus, world):
            raise ValueError(
                f"shared_gpus={cfg.shared_gpus} exceeds what either side has: "
                f"rollout={rollout_gpus}, training={world}."
            )
        table = ResourceTable(
            n_resources=rollout_gpus + world - cfg.shared_gpus,
            rollout_resources=rollout_gpus,
            tp_degrees=degrees,
        )
        if elastic is not None:
            assignment = slot_degrees_assignment(table, initial, cfg.shared_gpus)
        else:
            assignment = static_assignment(table, widths, initial, cfg.shared_gpus)
        return table, assignment

    def _initial_awake(self, cfg: SimConfig, assignment: Assignment) -> frozenset[Role]:
        """What serves at `t=0`: the rollout slots the static or multi-TP shape names, plus
        training when its claim does not collide with any of them. A colocated run starts on
        rollout."""
        elastic = cfg.elastic if cfg.elastic is not None and cfg.elastic.multi_tp else None
        if elastic is not None:
            initial_tp = elastic.initial_tp
            if initial_tp is None:
                initial_tp = min(elastic.tp_degrees)
            awake: set[Role] = set(assignment.uniform_awake(initial_tp))
        else:
            awake = set(assignment.rollout)
        training = assignment.training_roles[0]
        if assignment.is_placement_valid(awake | {training}):
            awake.add(training)
        return frozenset(awake)

    def _check_claims(self) -> None:
        """Refuse a strategy that assumes rollout keeps running when training takes every GPU."""
        assignment = self.coordinator.assignment
        for training in assignment.training_roles:
            conflicts = assignment.conflicts_of(training)
            if not conflicts:
                continue
            if callable(getattr(self.router.strategy, "bind_runtime", None)) and conflicts >= set(
                assignment.rollout
            ):
                raise ValueError(
                    f"Router strategy {self.cfg.routing_strategy!r} forecasts rollout running through training, "
                    "which never happens when training takes every rollout GPU."
                )

    def _maybe_elastic(self, trigger: str = "commit") -> bool:
        """Ask the elastic planner which roles should be awake, and apply the difference.

        A plan is one `Placement`: the roles that should serve once it lands. The catalogue an
        assignment describes never changes, so a plan cannot move a claim — only flip declared
        roles between awake and asleep — and the difference is applied in one transition.

        Must run at a committed point with the fleet settled: it reads every instance's
        resident count.

        Args:
            trigger: Where the seam was consulted. A planner reads it and decides whether this
                is a moment it acts on.

        Returns:
            bool: Whether the awake set changed.
        """
        if self._elastic_planner is None:
            return False

        from .elastic import ElasticState

        placement = self.coordinator.placement
        state = ElasticState(
            t=self.t,
            assignment=self.coordinator.assignment,
            desired=placement,
            residents={
                role: self.instances[role.index].n_active for role in placement.rollout_roles()
            },
            trigger=trigger,
            queue_depth=self.router.queue_len,
            train_version=self.train_version,
            n_pending_steps=0 if self._pending_step is None else 1,
            since_publish=self.t - self._last_publish_t,
        )
        plan = self._elastic_planner.plan(self.coordinator.table, state)
        if plan is None:
            return False
        self._check_placement(plan.placement)
        transition = self.coordinator.plan(plan.placement.roles)
        if transition.is_empty:
            return False
        return self._apply_diff(transition)

    def _check_placement(self, placement: Placement) -> None:
        """Refuse a plan whose placement disagrees with the catalogue or empties the rollout fleet.

        A `Placement` is resource-disjoint by construction but can be hand-built, so a planner
        could name a role the catalogue does not hold, or give one only part of its claim.
        Either would leave an instance serving a claim the engine no longer matches.

        A plan that drops the last rollout role while the coordinator still wants rollout serving
        would strand the fleet: only the training boundary hands GPUs back, and it wakes what its
        own take put to sleep, so nothing would wake these again. A colocated training step
        sleeps the whole fleet the same way, and that is the boundary's own transition rather
        than a plan, so it never reaches here.

        Raises:
            ValueError: If an awake role is unknown, holds a resource set other than its claim,
                or the plan leaves no rollout role awake while the coordinator still wants one.
        """
        if not placement.is_consistent(self.coordinator.assignment):
            named = sorted(str(role) for role in placement.roles)
            raise ValueError(f"Elastic plan is not consistent with the catalogue: {named!r}.")
        serving = self.coordinator.placement.rollout_roles()
        if serving and not placement.rollout_roles():
            awake = sorted(str(role) for role in serving)
            raise ValueError(
                f"Elastic plan would sleep every rollout role while {awake!r} is still wanted "
                "awake, and nothing would wake them again."
            )

    def _apply_diff(self, transition: Transition) -> bool:
        """Apply one placement difference, sleeping and waking in one transition.

        Ordering is load-bearing: abort the instances leaving, apply the transition, enqueue
        the aborted work, then emit. `Router.enqueue` observes coordinator state, so applying
        first keeps the row reporting the transition the enqueue happened against. A role the
        plan drops is not reported to the staleness policy: a reshape never was, and its work
        is already on its way back to the router.
        """
        aborted: list[Request] = []
        for role in sorted(transition.to_sleep):
            if role.kind is not RoleKind.ROLLOUT:
                continue
            aborted.extend(self.instances[role.index].abort_all(requeue=False))
        ready = self.coordinator.apply(transition, self.t)
        if aborted:
            self.router.enqueue(aborted, self.t)
        self._emit_transition(transition, ready, "reshape", aborted)
        return True

    def _abort_for_sleep(self, transition: Transition) -> list[Request]:
        """Empty every rollout instance a transition puts to sleep, and requeue its work.

        A sleeper releases its KV, so whatever it holds cannot be served there any more. The
        requests go back to the router, as a training take already returns them, rather than
        waiting out an instant that never comes. A transition can also name training, which
        holds no request to abort.
        """
        aborted: list[Request] = []
        for resource in sorted(transition.to_sleep):
            if resource.kind is not RoleKind.ROLLOUT:
                continue
            aborted.extend(self.instances[resource.index].abort_all(requeue=False))
        if aborted:
            self.router.enqueue(aborted, self.t)
            self.policy.on_interrupt(aborted, self._state())
        return aborted

    def _emit_transition(
        self,
        transition,
        ready: dict,
        reason: str,
        aborted=(),
        weight_load=frozenset(),
    ) -> None:
        """Report one applied transition and every lifecycle state it opened.

        A transition that moved nothing and paused nothing for a weight load is not an
        event: a disaggregated take moves nothing, and recording it would fill the stream
        with rows no reader can act on.
        """
        if transition.is_empty and not weight_load:
            return
        for resource in sorted(transition.touched):
            self.telemetry.write_lifecycle(
                self.t,
                resource,
                self.coordinator.lifecycle_of(resource),
                ready.get(resource),
            )
        self.telemetry.write_transition(
            self.t,
            self.train_version,
            reason,
            self.coordinator.assignment,
            transition,
            ready,
            n_interrupted=len(aborted),
            reprefill_tokens=sum(req.ctx for req in aborted),
            weight_load=weight_load,
            weight_load_until=(self.t + self.cfg.weight_load_time) if weight_load else None,
        )

    def _apply_transition(
        self,
        transition,
        reason: str,
        aborted=(),
        rollout_weight_load_s: float = 0.0,
        weight_load=frozenset(),
    ) -> dict:
        """Apply `transition` at the current time and report it."""
        ready = self.coordinator.apply(transition, self.t, rollout_weight_load_s)
        self._emit_transition(
            transition,
            ready,
            reason,
            aborted=aborted,
            weight_load=weight_load,
        )
        return ready

    @staticmethod
    def _default_ingress_groups(cfg: SimConfig) -> int:
        """Derive the ingress window when the caller did not supply the policy's.

        A policy without a horizon still needs a finite window, so fall back to
        two batches.
        """
        span = 2 if cfg.staleness_horizon is None else cfg.staleness_horizon + 1
        return span * cfg.batch_size

    def _grant_ingress_credits(self, amount: int) -> int:
        """Grant up to `amount` credits, capped at `n_versions * batch_size`
        lifetime total when `cfg.ingress_lifetime_cap` is set (`_ingress_cap`
        is `math.inf` otherwise, so `remaining` never binds and every
        request is granted in full). See `JobConfig.ingress_lifetime_cap`
        for why that cap is off by default.

        Scoped to the two speculative grant sites (the initial seed and the
        per-publish top-up). `_grant_drop_replacements` and `_apply_cancels`'s
        non-DROP credit bypass this entirely, capped or not: each backfills a
        group the cap already counted once, before a policy discarded it
        permanently, so capping them too would stop GC-style policies (ROLL,
        Dressage, TRL, verl_v1's drop strategy, prime_rl's ready-pool sweep)
        from refilling their working set once the cap is reached.

        Returns the amount actually granted, which may be less than requested.
        """
        remaining = max(0, self._ingress_cap - self._ingress_granted)
        granted = max(0, min(amount, remaining))
        self._ingress_group_credits += granted
        self._ingress_granted += granted
        return granted

    def _state(self) -> SimState:
        return SimState(
            now=self.t,
            train_version=self.train_version,
            rollout_version=self.rollout_version,
            batch_size=self.cfg.batch_size,
            group_size=self.cfg.group_size,
            max_staleness=self.cfg.staleness_horizon or 0,
            inflight=self.inv.inflight,
            ready=self.inv.ready,
            ready_groups=self.inv.ready_groups,
            n_admitted=self.inv.n_admitted,
            n_consumed=self.inv.n_consumed,
            n_instances=self.cfg.n_instances,
            kv_capacity_tokens=sum(
                inst.kv_blocks * inst.block_size
                for inst in self.instances
                if self.coordinator.is_routable(inst.instance_id)
            ),
            max_model_len=self.cfg.max_model_len or (
                (self.cfg.max_prompt_length or 0) + (self.cfg.max_output_length or 0)
            ),
            groups=self._ledger.views(),
        )

    def _emit_inventory(self) -> None:
        """Log the policy's inventory, for a policy that exposes one.

        Probed rather than declared, the same way `SchedulingRuntime` reads it,
        so a policy with no buffer model stays silent instead of raising.
        """
        if not self.telemetry.enabled:
            return
        get_snapshot = getattr(self.policy, "inventory_snapshot", None)
        if get_snapshot is None:
            return
        self.telemetry.write_inventory(
            self.t,
            self.train_version,
            self.rollout_version,
            get_snapshot(self._state()),
        )

    def _next_request_shape(self) -> tuple[int, int, int, tuple]:
        """
        Return `(group_id, prompt_len, target_len)` for the next request.

        Both lengths come from the same workload group, so the prompt/response
        pairing is the one that was observed rather than a product of two
        independent modulo lookups.

        The pair is capped on its **total**, not per dimension: the serving
        stack budgets `max_prompt_length + max_output_length` of context, so a
        short prompt leaves the remainder available for generation. See
        `clip_total_length`.

        Returns:
            tuple[int, int, int]: The group id and the system-capped lengths.
        """
        group_id, prompt_len, output_len = self.workload.request(self.next_rid)
        prompt, target = clip_total_length(
            prompt_len,
            output_len,
            self.cfg.max_prompt_length,
            self.cfg.max_output_length,
        )
        return group_id, prompt, target, ()

    def _next_agentic_request_shape(self) -> tuple[int, int, int, tuple]:
        """
        Return `(group_id, prompt_len, trajectory)` for the next agentic request.

        Mirrors `_next_request_shape`, capped the same way via `clip_agentic_trajectory`.

        Returns:
            tuple[int, int, int, tuple]: The source group id, the system-capped
                prompt length, the first turn's capped length, and the remaining
                turn plan.
        """
        group_id, prompt_len, trajectory = self.agentic_workload.request(self.next_rid)
        prompt, trajectory = clip_agentic_trajectory(
            prompt_len,
            trajectory,
            self.cfg.max_prompt_length,
            self.cfg.max_output_length,
            self.cfg.max_model_len,
        )
        # Same tuple shape as the non-agentic one, so one staging call can take
        # either. The first turn's length is the request's `target_len`; the rest
        # of the plan lives on the Trajectory and is consumed turn by turn in
        # `_collect`.
        return group_id, prompt, trajectory.first_gen_len, tuple(trajectory.turns)

    def _training_sequence_length(self, req: Request) -> int:
        """Return the length the trainer sees, which is not the length generated.

        Rollout and training cap differently:

        - Generation gets a *shared* budget, `response_length + prompt_length` less the
          prompt actually consumed, so a short prompt buys extra output room and the
          engine can emit well past the nominal response cap.
        - Training gets *per-dimension* caps: the sample handed to the trainer holds at
          most `max_output_length` response tokens whatever the prompt length was.

        So the trained length is `min(prompt, max_prompt) + min(response, max_output)`,
        and the tokens past the cap are charged to rollout but not to training.

        Returns:
            The context length the trainer would see, floored at one token.
        """
        if self.cfg.max_output_length is None:
            return req.ctx
        prompt = min(req.prompt_len, self.cfg.max_prompt_length or req.prompt_len)
        return max(1, prompt + min(req.generated, self.cfg.max_output_length))

    def _dispatch_router(self) -> int:
        """Place whatever the router can place right now.

        Called only after a committed capacity release: a finished request, a
        preemption, or a weight update. A dispatch at any other moment is a
        provable no-op, because `add_request`'s binding gate is a block count
        and nothing else in the attempt varies with time. See
        `component/rollout/router/router.py`.

        Returns:
            How many requests were placed.
        """
        placed = self.router.dispatch(
            self.t,
            can_admit=self._can_place_from_router,
            on_placed=self._commit_router_placement,
            on_decision_refused=self._commit_router_refusal,
        )
        if not placed:
            return 0
        self.telemetry.emit_instance_all(self.instances)
        self.telemetry.emit_gateway(self.t, self.router, self.instances)
        self._emit_inventory()
        return len(placed)

    def _can_place_from_router(self, req: Request) -> bool:
        """Whether placement may atomically admit `req`'s staged group."""
        if self.inv.is_admitted(req.group_id):
            return True
        # A group is admitted whole, so the slot check is for the whole group.
        # `inflight` is exactly the set that holds a container: admitted, not
        # yet finished, and a parked turn stays in it.
        cap = self.cfg.max_active_trajectories
        if cap > 0 and len(self.inv.inflight) + self.cfg.group_size > cap:
            return False
        return self.policy.admit_quota(self._state()) >= self.cfg.group_size

    def _commit_router_placement(
        self, req: Request, instance_id: int, decision_trace: dict | None = None
    ) -> None:
        """Admit `req`'s group if this is its first placement, then report the placement.

        The two halves are not symmetric and the shape says so: admission
        happens once per group, at whichever member lands first, while the
        report happens on every placement. The three loopback paths -- a weight
        update's abort, a preemption overflow reclaim, a returning tool call
        -- re-place a group that was admitted long ago, so for them this is a
        placement report and nothing else.
        """
        if not self.inv.is_admitted(req.group_id):
            self._admit_group(req.group_id)
        self.policy.on_route(req, instance_id, self._state())
        if decision_trace is not None:
            self.telemetry.write_route_decision(self.t, req, decision_trace)
            self._fold_route_decision(decision_trace)

    def _commit_router_refusal(self, req: Request, trace: dict) -> None:
        """Report a decision trace for a placement the strategy refused
        outright. `select` returned None because every candidate was gated
        out. Unlike `_commit_router_placement`, nothing was actually placed:
        no group admission, no `policy.on_route`. The trace is still logged
        (if `telemetry_level` is `full`, so a refusal is visible in the
        stream for a deep dive, with its `chosen_instance_id` set to None),
        but it is tallied separately from a placement's branch counts and
        token-loss sums. See `_fold_route_refusal`.
        """
        self.telemetry.write_route_decision(self.t, req, trace)
        self._fold_route_refusal()

    def _fold_route_refusal(self) -> None:
        """Tally one refusal attempt. Deliberately separate from
        `_fold_route_decision`: a refusal fires once per dispatch retry for
        a request that stays blocked, not once per request, so folding it
        into the same counters `_fold_route_decision` maintains would let a
        long retry streak dominate numbers meant to describe placement
        outcomes. See `RouteDecisionStats.refused`.
        """
        self._route_decision_totals["refused"] += 1

    def _fold_route_decision(self, trace: dict) -> None:
        """Add one decision trace to the run's running tally.

        Only called with a non-None trace, i.e. only when the active
        strategy opted into building one. See `RouteDecisionStats`.
        """
        totals = self._route_decision_totals
        totals["decisions"] += 1
        lost = trace["best_hit_tokens"] - trace["chosen_matched_tokens"]
        branch = trace["branch"]
        if branch == "imbalanced":
            totals["imbalanced"] += 1
            totals["imbalanced_tokens_lost"] += lost
        elif branch == "scored":
            totals["scored"] += 1
        elif branch == "scored_gated_fallback":
            totals["scored_gated_fallback"] += 1
            totals["scored_gated_fallback_tokens_lost"] += lost
        elif branch == "no_score_fallback":
            totals["no_score_fallback"] += 1
        else:
            raise ValueError(f"Unknown route-decision branch {branch!r}.")

    def _admit_group(self, group_id: int) -> None:
        """A staged group lands on an instance for the first time.

        Atomic with that first placement rather than with staging: `v_traj` is
        fixed here, so a group the router held through a weight update is
        admitted against the version that actually generates it. Admitting the
        whole group at once, off one member's placement, is what keeps a group
        the indivisible unit of consumption -- its siblings are already queued
        and will follow.
        """
        group = self.inv.admit(group_id)
        for member in group:
            member.v_traj = self.rollout_version
            member.admit_time = self.t
        self.router.rekey(group)
        self.policy.on_admit(group, self._state())
        self._ledger.begin(group, self.rollout_version, self.t)
        for member in group:
            self.telemetry.write_request("admit", self.t, member)

    def _stage(self, dispatch: bool = True) -> int:
        """
        Offer credited dataset groups to the router without admitting them.

        Staging only decides how much of the dataset the router can see. The staleness
        policy gates admission one layer later, in `_can_place_from_router`, and `v_traj` is
        fixed only when a placement commits. The credit must stay independent of the policy:
        the number of staged groups is the candidate set `sort_key` orders, so a
        policy-dependent width would change which request gets placed.

        Returns:
            int: Responses staged by this call. Zero means no credit was left, which `run`
                reads as one of its livelock signals.
        """
        staged = 0
        while self._ingress_group_credits > 0:
            group = (
                self._stage_one_agentic_group()
                if self.agentic_workload is not None
                else self._stage_one_group()
            )
            staged += len(group)
            self._ingress_group_credits -= 1
        if staged:
            self.telemetry.emit_gateway(self.t, self.router, self.instances)
            if dispatch:
                self._dispatch_router()
        return staged

    def _stage_one_group(self) -> list[Request]:
        """Create one prompt group and expose it to placement admission."""
        return self._stage_group(self._next_request_shape)

    def _stage_one_agentic_group(self) -> list[Request]:
        """Create one group of multi-turn trajectories and expose it to placement."""
        return self._stage_group(self._next_agentic_request_shape)

    def _stage_group(self, next_shape) -> list[Request]:
        """Build one group from `next_shape` and put it in front of the router.

        One path for both workload kinds, because everything except how a single
        request is shaped is identical: the rid and group-id counters, registering
        the trajectory, staging the group, enqueuing it, and one telemetry row per
        member. Those ten lines used to be copied into both callers, so a change to
        any of them -- a new container to register in, an extra telemetry field --
        had to be made twice and nothing caught the omission.

        `next_shape` returns `(source_group_id, prompt_len, target_len, turns)`, the
        last entry empty for a single-turn request.
        """
        group: list[Request] = []
        group_id = self.next_group_id
        registered = 0
        for index in range(self.cfg.group_size):
            source_group_id, prompt_len, target_len, turns = next_shape()
            req = self._Request(
                rid=self.next_rid,
                group_id=group_id,
                group_index=index,
                source_group_id=source_group_id,
                prompt_len=prompt_len,
                target_len=target_len,
                v_traj=self.rollout_version,
            )
            self.inv.trajectories[req.rid] = Trajectory(request=req, pending_turns=list(turns))
            if turns:
                # Registers the session before it has ever parked, so a
                # scheduler can mark it for hang while it is still resident on
                # an instance (`AgentProxy.register_session`).
                self.agent_proxy.register_session(req.rid)
                registered += 1
            elif getattr(self.agent_proxy.scheduler, "requires_agentic_workload", False):
                # Such a scheduler decides first placement through sessions, and
                # an unregistered request would be invisible to it and then
                # never pinned or placed. Refuse to start rather than stall.
                raise ValueError(
                    f"{self.agent_proxy.scheduler.name} decides first placement through "
                    "agent-proxy sessions, so every request needs at least one tool "
                    f"turn; rid {req.rid} has none."
                )
            self.next_rid += 1
            group.append(req)

        self.next_group_id += 1
        self.inv.staged[group_id] = group
        self.router.enqueue(group, self.t)
        for req in group:
            self.telemetry.write_request("enqueue", self.t, req)
        self.telemetry.register_agent_sessions(registered, self.t)
        return group

    def run(self) -> SimResult:
        """Simulate until the configured versions are done, or a livelock."""
        result = self.run_until(math.inf)
        assert isinstance(result, SimResult), "An infinite target cannot pause."
        return result

    def __getstate__(self) -> dict:
        """Everything except how the run was being observed.

        Probes wrap simulator methods with closures stored in the instance
        dictionary, which cannot be pickled and are the loader's to attach again.
        """
        state = self.__dict__.copy()
        for method in HOOKS.values():
            state.pop(method, None)
        state.pop("_probe_bus", None)
        return state

    def attach_telemetry(self, store: JsonlStore | None, level: str) -> None:
        """Replace how this run is observed, without touching the simulation.

        Used to continue a saved run under a different level or store than it was
        written with. Nothing the simulation does depends on the level, which
        `tests/test_telemetry_logging_neutral.py` establishes, but which instances
        batch their iterations does follow from it, so that is recomputed. The
        existing sink is rebound rather than replaced, so it keeps its write
        position and its duplicate-sample keys.

        The level is written to this simulator's own `cfg`, which is the object the
        constructor was given, so a `SimConfig` shared across simulators sees the new
        level. A loaded simulator holds an unpickled copy and is not affected.

        Args:
            store: Where to write, or None for no output.
            level: The telemetry level, one of the names `check_level` accepts.

        Raises:
            ValueError: If `level` is not a known level.
        """
        if store is self.telemetry.store:
            # A same-store rebind keeps agent changes buffered, since rows emitted after
            # it may still precede them. Write the subset that is safe to order now.
            self.telemetry.flush_agent(upto=self._agent_future_floor())
        self.telemetry.rebind(store, level, self.instances)
        self.cfg.telemetry_level = level
        for comp in self._rollout_components:
            comp.batches_iterations = self.telemetry.instance_stream_suppressed(comp.cid)

    def run_until(self, t_target: float) -> SimResult | Pause:
        """Simulate until the clock reaches `t_target`, or the run ends.

        The stop is exact. The engine pauses inside its loop once every event at
        or before the target is committed, rolling back what it had produced past
        it, without aligning the fleet. The reported time is never earlier than
        the committed clock, so a committing event that aligned the fleet to an
        instance whose clock was already ahead reports the time after that
        alignment, not the target.

        A later call continues from where this one stopped.

        Args:
            t_target: The time to stop at. A target at or behind the
                current clock returns immediately without advancing anything,
                unless the run is already over, which is reported instead.

        Returns:
            SimResult | Pause: A `SimResult` if the run is over, whether it
                finished or livelocked, and for every target once it is, so a
                finished run is never mistaken for a paused one. Otherwise a
                `Pause`, whose `train_version` is already the configured total
                if the final step published at or after the target, and the
                next call returns the `SimResult`.

        Raises:
            ValueError: If `t_target` is NaN, which no clock reaches and which
                would silently run to completion.
        """
        if math.isnan(t_target):
            raise ValueError("run_until needs a time to stop at, got NaN.")
        try:
            if self.train_version >= self.cfg.n_versions:
                self._settled = True
                return self._result()
            # Both livelock checks return before the engine runs, so the counter
            # never exceeds its limit at a pause.
            if self._idle_rounds > self.cfg.livelock_rounds:
                self._settled = True
                return self._result(livelocked=True)
            now = max(self.t, self._paused_at)
            if now >= t_target:
                self._settled = True
                return Pause(t=now, train_version=self.train_version)
            self._pause_target = t_target
            try:
                self._settled = False
                return self._run_rounds()
            finally:
                self._pause_target = math.inf
        finally:
            self._flush_agent_at_return()

    def _flush_agent_at_return(self) -> None:
        """Write the agent rows a caller can read without disturbing future order."""
        floor = self._agent_floor
        self._agent_floor = None
        self.telemetry.flush_agent(upto=floor if floor is not None else self._agent_future_floor())

    def _agent_future_floor(self) -> float:
        """The earliest instant any future agent row can carry, for a safe flush.

        A park is stamped with its instance's clock, which never moves backwards, and a
        tool return fires no earlier than the proxy's next scheduled event. A completion
        or discard emits at `self.t`, which is monotonic. All three bound the next row.
        """
        floor = self.t
        for inst in self.instances:
            floor = min(floor, inst.t_local)
        future = self.agent_proxy.next_event_time()
        if future is not None:
            floor = min(floor, future)
        return floor

    def _run_rounds(self) -> SimResult | Pause:
        pbar = tqdm(
            total=self.cfg.n_versions,
            desc="simulate versions",
            unit="ver",
            dynamic_ncols=True,
            initial=self.train_version,
        )
        try:
            while self.train_version < self.cfg.n_versions:
                if self._resume is not None:
                    resume, self._resume = self._resume, None
                    self._paused_at = 0.0
                    had_batch, before = resume.had_batch, resume.before
                    paused = self._run_engine(resume=True)
                    self._flush_agent_at_return()
                else:
                    self._stage()

                    # The authoritative take, and the only one: `_run_engine`'s own
                    # check is a `consume=False` peek that deliberately does not run
                    # the policy's eviction hook. That split is the real framework's
                    # shape, a trainer waits for a sampleable batch, assembles it,
                    # re-checks it live, and goes back to waiting if the recheck
                    # emptied it, so the extra rounds here are modelled, not noise.
                    # A consumed batch still waiting for training's GPUs is this round's
                    # work, so taking another would overwrite it.
                    pending_at_start = self._pending_step is not None
                    batch = None if pending_at_start else self._next_batch(consume=True)
                    if batch is not None:
                        self._start_training(batch)
                        self._idle_rounds = 0
                    elif not pending_at_start:
                        self.policy.on_batch_unavailable(self._state())
                        if not self.inv.inflight and self._stage() == 0 and not self._has_work_pending():
                            self._idle_rounds += 1
                            if self._idle_rounds > self.cfg.livelock_rounds:
                                self._settled = True
                                return self._result(livelocked=True)
                            continue
                    had_batch = batch is not None or pending_at_start

                    # One call, both cases. With a step running it advances to that
                    # step's deadline and publishes it, with none it advances until
                    # a batch is worth taking. The engine reads which from
                    # `training_system`, so there is nothing to pass.
                    before = (self.t, len(self.inv.inflight), len(self.inv.ready), len(self.inv.dropped))
                    paused = self._run_engine()
                    self._flush_agent_at_return()

                if paused:
                    self._resume = _Resume(had_batch, before)
                    # The last commit may have aligned the fleet to an instance already ahead.
                    t_pause = max(self.t, self._pause_target)
                    self._paused_at = t_pause
                    self._settled = True
                    return Pause(t=t_pause, train_version=self.train_version)

                if had_batch:
                    pbar.set_postfix(t=f"{self.t:.1f}s", refresh=False)
                    pbar.update(1)
                    if self.t >= self._pause_target:
                        self._settled = True
                        return Pause(t=self.t, train_version=self.train_version)
                    continue

                after = (self.t, len(self.inv.inflight), len(self.inv.ready), len(self.inv.dropped))
                self._idle_rounds = 0 if after != before else self._idle_rounds + 1
                if self._idle_rounds > self.cfg.livelock_rounds:
                    self._settled = True
                    return self._result(livelocked=True)
                if self.t >= self._pause_target:
                    self._settled = True
                    return Pause(t=self.t, train_version=self.train_version)

            self._settled = True
            return self._result()
        finally:
            pbar.close()

    def _has_work_pending(self) -> bool:
        """Whether anything could still make progress without new staging.

        Read only by `run`'s livelock counter, together with an empty `inflight`
        and a staging pass that credited nothing: all three true means a round
        genuinely cannot advance.
        """
        return (
            self._pending_step is not None
            or any(inst.n_waiting for inst in self.instances)
            or bool(self.router)
        )

    def _next_batch(self, consume: bool) -> list[Request] | None:
        """Return the next training batch, or None while the policy's sampling gate is closed.

        The only place a batch is requested, so `run` and the engine's stop check cannot disagree.
        Also the only place `on_batch_attempt` is called, but only when `consume` -- every real
        system this policy layer models checks its own L3 bound live, right as a batch is
        actually taken for training, not on a timer decoupled from consumption, and not on a
        peek that merely asks whether one might be ready.

        `consume=False` is `_run_engine`'s own `stop_on_batch` check, reached mid-event-loop
        where another instance can still have an uncommitted, speculative event queued.
        `on_batch_attempt`'s cancels run through `_apply_cancels`, which dispatches through the
        router -- unsafe there, the same precondition `_apply_diff` documents -- so eviction
        is deferred to the next `consume=True` call, always made from `run`'s own loop at a
        fully-committed point. `peek_batch` alone (pre-eviction, a superset of what `take_batch`
        can select) never under-reports availability, so deferring costs at most one extra
        `_run_engine` round-trip, never a missed stop.
        """
        st = self._state()
        if not self.policy.can_sample(st):
            return None
        if consume:
            cancels = self.policy.on_batch_attempt(st)
            if cancels:
                self._apply_cancels(cancels)
                # `_apply_cancels` credits a replacement for everything it
                # evicted, but credits after `_discard` has already staged, so
                # nothing consumes that credit here. Stage now: this is the
                # committed point the eviction happened at, and the alternative
                # is `run`'s next round, which waits for the engine to advance
                # to its next event -- tens of seconds, during which the
                # replacement half of the batch is missing while the rest of
                # it is already generating.
                self._stage()
                st = self._state()
            return self.policy.take_batch(st)
        return self.policy.peek_batch(st)

    def _collect(self, done: list[Request]) -> None:
        """Retire finished responses, releasing a group once it is whole."""
        complete: list[list[Request]] = []
        for req in done:
            if self._park_for_tool_call(req):
                continue
            # A real completion, not a handoff: a registered session (`_stage_group`)
            # has run out of turns, so the agent proxy stops tracking it (PSRL's
            # `/programs/release`). A no-op for a non-agentic request, which was
            # never registered.
            # A non-agentic request was never registered with the proxy, and emitting
            # here regardless would log a spurious all-zero row for every such run.
            was_agentic_session = req.rid in self.agent_proxy.sessions
            self.agent_proxy.end_session(req.rid)
            if was_agentic_session:
                self._emit_agent(self.t)
            whole = self.inv.retire(req)
            # complete_time is already set by the engine via t_local. Do not overwrite.
            self.telemetry.write_request("complete", self.t, req)
            self._observe_completion(req)
            self._ledger.complete(req)
            if whole is not None:
                complete.append(whole)
        if not complete:
            return
        # One snapshot after every completion, so each policy call sees this batch.
        st = self._state()
        for group in complete:
            if self.policy.on_group_complete(group, st) is CompleteAction.DROP:
                reason = self._drop_reason_for_complete(group)
                self.inv.drop(group, {group[0].group_id: reason})
                for member in group:
                    self.telemetry.write_request("drop", self.t, member, drop_reason=reason)
                self._ledger.drop(group[0].group_id)
                self._grant_drop_replacements([group])
            else:
                self.inv.release(group)
        self._emit_inventory()

    def _emit_agent(self, t: float) -> None:
        """Log the agent proxy's state at the physical instant `t` of the change.

        `t` can be out of processing order: a park's `complete_time` is the instance's
        own clock, which can overshoot the instant its completion was collected at, and a
        tool return fires at its own scheduled time even when alignment has already run an
        instance past it. `SimTelemetry.emit_agent` buffers rows and writes them in
        non-decreasing `t`, so the physical instant is kept here rather than replaced by
        the committed clock.
        """
        self.telemetry.emit_agent(
            t, self.agent_proxy, self._tool_returns, self._session_continues, self._session_hangs
        )

    def _park_for_tool_call(self, req: Request) -> bool:
        """Pause a just-retired agentic turn for its tool call instead of finishing it.

        Three steps, because three different things own them: the trajectory
        says whether its turn ending is a handoff, it starts the call, and the
        agent proxy takes over waiting for it. A park is a dispatch to that
        component, exactly as placing a request on an instance is a dispatch to
        that instance, which is what lets `_run_engine` seed and refresh it
        the same way.

        Called first in `_collect`'s per-request loop, which only ever sees an
        already-committed completion, so `begin_tool_call`'s mutations need no
        undo protection (same reasoning as `instance_id`/`consume_version` in
        `_REQUEST_FIELDS`'s docstring). That transition reuses
        `ReqStatus.WAITING` rather than a new status: nothing reads that status
        as implying instance residency, and a new C++-side enum member would
        need a rebuild of the committed `.so`.

        Looks up `req.rid` with `.get`, not `[]`: a request that reached
        `_collect` without ever being staged (as in white-box tests that
        construct a `Request` directly) has no trajectory entry, which is
        indistinguishable from one with no pending turns -- same tolerant
        reasoning as `_discard`'s `self.inv.trajectories.pop(req.rid, None)`.

        Returns:
            bool: Whether `req` was parked. `_collect` skips its normal
                completion bookkeeping when this is True.
        """
        traj = self.inv.trajectories.get(req.rid)
        if traj is None or not traj.has_next_turn:
            return False
        # The call starts when the turn actually ended, not when this loop got
        # around to collecting it. The two differ by the distance between the
        # instance's own clock and the global one, and charging that distance to
        # the tool would stretch every replayed `tool_latency` by up to a step.
        completed_at = req.complete_time if req.complete_time is not None else self.t
        if self.telemetry.turns:
            # Written before `begin_tool_call`, which clears `complete_time`:
            # this row is the record of the turn that just ended.
            self.telemetry.write_request("park", completed_at, req)
        traj.begin_tool_call(completed_at)
        self.agent_proxy.accept(traj)
        self._emit_agent(completed_at)
        return True

    def _resume_from_tool_call(self, t_event: float) -> None:
        """Fold the tool call `AgentProxy` just committed into its trajectory's
        request and send it back to the router.

        `t_event` is the call's own fire time, and is what the resume telemetry
        records: the request becomes dispatchable then, even though the router
        only sees it once the fleet is aligned to this event (`self.t`, which can
        be later because an instance may have run its next step past this
        instant). Stamping the row with `self.t` instead would fold that
        alignment delay into the replayed tool wait; the delay is real, but it is
        queueing, and the next turn's `dispatch_time` is where it shows up.
        last speculated on -- `_run_engine` only calls this right after
        confirming that component's queued event is the one that fired.
        `prompt_len` stays frozen (see `Trajectory.begin_tool_call`'s
        docstring): the tool tokens and the next turn's budget both go into
        `generated`/`target_len` instead, which is what keeps every block this
        rid has ever cached addressable under the same `("r", rid, j)` key. No
        `cancel()`/`abort_all()` call is needed: `_retire` already freed this
        request's KV with its hashes kept, when the turn ended.

        `commit` returns None when the session scheduler hung this trajectory
        before its call fired: it moved to `agent_proxy.hung` instead, and
        there is nothing to enqueue until a scheduler tick continues it.
        """
        resumed = self.agent_proxy.commit()
        self._tool_returns += 1
        if resumed is None:
            if self.telemetry.turns:
                # The tool has returned and the scheduler is withholding the session. The row marks where
                # the tool wait ends and the hang begins, which no other row records, since the matching
                # resume is stamped when a tick continues it.
                self.telemetry.write_request("hold", t_event, self.agent_proxy.held_request)
            self._emit_agent(t_event)
            return
        if not self._admit_at_tool_return(resumed):
            self._session_hangs += 1
            if self.telemetry.turns:
                self.telemetry.write_request("hold", t_event, resumed)
            self._emit_agent(t_event)
            return
        if self.telemetry.turns:
            self.telemetry.write_request("resume", t_event, resumed)
        self._emit_agent(t_event)
        # A session the scheduler never hung is still active, and an active
        # program returns to its own instance immediately -- no tick, no
        # capacity check, no re-placement. A strategy that places only what it
        # is told therefore has to be told here, before the dispatch that
        # follows this resume.
        #
        # Unless trajectory-sticky is on: then the router owns this decision,
        # and writing a pin here would hand the request to the strategy before
        # the sticky layer ran, making the flag's priority a fiction. The
        # strategy still has to offer the request to dispatch (`pick_queued`),
        # which it does for any request whose own instance is live when the
        # router set `trajectory_sticky` on it.
        set_pin = getattr(self.router.strategy, "set_pin", None)
        if (
            not self.router.enable_trajectory_sticky
            and callable(set_pin)
            and resumed.instance_id is not None
        ):
            set_pin(resumed.rid, resumed.instance_id)
        self.router.enqueue([resumed], self.t)

    def _admit_at_tool_return(self, resumed: Request) -> bool:
        """Whether the scheduler lets a resumed session go straight back out.

        False here means the trajectory has been moved to `agent_proxy.hung`,
        the same container a hang puts it in, so a later tick's continue is what
        releases it. Nothing is enqueued or pinned in that case.

        Only a scheduler that sets `decides_tool_return` is consulted, and only
        it pays for the snapshot: a turn boundary happens far more often than a
        tick, and every other scheduler's answer is the engine's own
        unconditional placement.
        """
        scheduler = self.agent_proxy.scheduler
        if not scheduler.decides_tool_return:
            return True
        traj = self.inv.trajectories.get(resumed.rid)
        if traj is None:
            return True
        instances = [
            InstanceCapacity(
                instance_id=inst.instance_id,
                total_kv_tokens=inst.kv_blocks * inst.block_size,
                used_tokens=inst.blocks_used() * inst.block_size,
                tp=inst.tp,
            )
            for inst in self.instances
        ]
        target = next((i for i in self.instances if i.instance_id == resumed.instance_id), None)
        sessions = self.agent_proxy.held_session_infos(instance_id=resumed.instance_id)
        if target is not None:
            sessions += self._instance_session_infos(target)
        info = self.agent_proxy.session_info(resumed.rid, traj, tool_returned=True)
        if scheduler.admit_at_return(instances, sessions, info):
            return True
        self.agent_proxy.hold(traj)
        return False

    def _generate_status_session_infos(self) -> list[SessionInfo]:
        """Sessions still resident on an instance, PSRL's generate status.

        `AgentProxy` only ever sees a trajectory once it parks, so the
        generate-status half of a scheduler's view has to be built here, from
        the fleet. Restricted to a trajectory with a turn still to come
        (`has_next_turn`): one that is about to really finish is not a session
        a scheduler can hang or continue, it is simply a request about to
        complete.
        """
        return [
            info
            for inst in self.instances
            for info in self._instance_session_infos(inst)
        ]

    def _instance_session_infos(self, inst) -> list[SessionInfo]:
        """The generate-status sessions resident on one instance.

        Split out of `_generate_status_session_infos` because the return gate
        prices a single instance many times more often than a tick prices the
        whole fleet.
        """
        infos = []
        for req in (*inst.waiting, *inst.running):
            traj = self.inv.trajectories.get(req.rid)
            if traj is None or not traj.has_next_turn:
                continue
            state = self.agent_proxy.sessions.get(req.rid)
            if state is None:
                continue
            state.total_tokens = max(state.total_tokens, req.prompt_len + req.generated)
            infos.append(
                SessionInfo(
                    session_id=req.rid,
                    instance_id=inst.instance_id,
                    status=STATUS_GENERATE,
                    hang_state=SESSION_RUNNING,
                    total_tokens=state.total_tokens,
                    tool_returned=True,
                    has_run=True,
                    remaining_gen=remaining_generation(req),
                )
            )
        return infos

    def _unplaced_session_infos(self) -> list[SessionInfo]:
        """Registered sessions sitting in the router queue, on no instance yet.

        A trajectory awaiting its first placement is resident on no instance and
        parked for no tool call, so neither other snapshot source can see it.
        The same is true of an agentic request an engine-level preemption pushed
        back into the router: it is in no instance's waiting/running list and in
        neither proxy container, and its `instance_id` still names the instance
        it was evicted from, so it must be reported here rather than trusted.

        Reported with `instance_id=None`, which a scheduler that only hangs and
        continues drops on sight. Reading the queue is safe: `versions`,
        `depths` and `candidates_version` all inspect without removing.
        """
        infos = []
        for version, depth in self.router.queue.depths().items():
            for req in self.router.queue.candidates_version(version, depth):
                state = self.agent_proxy.sessions.get(req.rid)
                if state is None:
                    continue
                state.total_tokens = max(state.total_tokens, req.prompt_len + req.generated)
                infos.append(
                    SessionInfo(
                        session_id=req.rid,
                        instance_id=None,
                        status=STATUS_GENERATE,
                        hang_state=SESSION_RUNNING,
                        total_tokens=state.total_tokens,
                        tool_returned=True,
                        # A preempted request keeps the instance it was evicted
                        # from, even though it is queued here; a never-placed
                        # one has no instance. This is what separates the
                        # ready tier from the brand-new tier.
                        has_run=req.instance_id is not None,
                        remaining_gen=remaining_generation(req),
                    )
                )
        return infos

    def _note_policy_groups(self) -> None:
        """Hand a group-aware scheduler the policy's exact blocking and lookahead sets.

        Both hooks are optional: a scheduler that does not implement them is told nothing, and
        a policy that cannot identify the sets leaves the base-class defaults, so neither side
        has to know whether the other one cares.
        """
        scheduler = self.agent_proxy.scheduler
        note_blocking = getattr(scheduler, "note_blocking_groups", None)
        if callable(note_blocking):
            note_blocking(self.policy.blocking_group_ids(self._state()))
        note_lookahead = getattr(scheduler, "note_lookahead_groups", None)
        if callable(note_lookahead):
            note_lookahead(self.policy.lookahead_group_ids(self._state()))

    def _session_tick(self, t_event: float) -> None:
        """Ask `agent_proxy.scheduler` which sessions to hang and continue,
        and apply the answer.

        Called only from `_run_engine`'s `AGENT_PROXY` branch, after the fleet
        has already been rolled back and realigned to this instant
        (`_rollback_rollout_fleet_and_align`), the same precondition `_resume_from_tool_call`
        relies on for its own `router.enqueue`.

        `t_event` is the tick's own due time, and is what the resume telemetry
        records, for the reason `_resume_from_tool_call` gives: `self.t` can be
        later, because an instance may have run its next step past this instant,
        and that delay is queueing, not the scheduler's decision.
        """
        instances, sessions = self._session_snapshot()
        self._note_policy_groups()
        to_hang, to_continue = self.agent_proxy.scheduler.decide(instances, sessions)
        if self.router.enable_trajectory_sticky:
            # Sticky means a resumed session never changes instance. The
            # scheduler's own packing can name a different one -- the original
            # variant's `continue_scope="global"` is built to re-pack across the
            # fleet -- so replace every target with the session's own last
            # placement here, before `apply_continue` rewrites the request and
            # before the strategy is told where to put it. A session that never
            # ran has no origin and keeps the scheduler's answer, and so does a
            # target on another tensor-parallel degree, which the scheduler
            # priced with the re-prefill it costs.
            origin = {
                info.session_id: info.instance_id
                for info in sessions
                if info.instance_id is not None
            }
            tp_by_instance = {cap.instance_id: cap.tp for cap in instances}
            to_continue = [
                (sid, _sticky_continue_target(origin.get(sid), iid, tp_by_instance))
                for sid, iid in to_continue
            ]
        hang_result = self.agent_proxy.apply_hang(to_hang)
        self._apply_deferred_hang_mode(hang_result.deferred)

        # A continue names one of two things. A session the proxy is holding has
        # to go back into the router, so its request must be re-enqueued. A
        # session still waiting for its first placement is already queued and
        # only needs its target recorded, which is what `set_pin` is for. Only a
        # scheduler that decides first placement ever produces the second kind.
        held = [(sid, iid) for sid, iid in to_continue if sid in self.agent_proxy.hung]
        unplaced = [(sid, iid) for sid, iid in to_continue if sid not in self.agent_proxy.hung]
        resumed = self.agent_proxy.apply_continue(held)
        set_pin = getattr(self.router.strategy, "set_pin", None)
        if callable(set_pin):
            # Both kinds: a held session's continue target and a queued
            # session's first placement are both decisions the scheduler has
            # already made, and the dispatch below is what executes them.
            for sid, instance_id in to_continue:
                set_pin(sid, instance_id)

        self._session_hangs += len(hang_result.hung) + len(hang_result.deferred)
        self._session_continues += len(resumed)
        if hang_result.hung or hang_result.deferred or resumed:
            # NOTE(claude): Only when the tick itself changed something. The alignment just
            # above can overshoot `t_event` and collect a completion with its own, later
            # physical time, which already has its own emission there.
            self._emit_agent(t_event)
        if resumed:
            if self.telemetry.turns:
                for req in resumed:
                    self.telemetry.write_request("resume", t_event, req)
            self.router.enqueue(resumed, self.t)
        self.agent_proxy.arm_tick(self.t + self._session_tick_interval_s)

    def _session_snapshot(self) -> tuple[list[InstanceCapacity], list[SessionInfo]]:
        """What a session scheduler is allowed to see, at this instant.

        Shared by `_session_tick` and `_session_tick_would_act` so the filter
        and the decision are looking at the same quantities. Reading it before
        the fleet is aligned is fine for the filter and not for the decision,
        which is the whole reason the filter exists.
        """
        instances = [
            InstanceCapacity(
                instance_id=inst.instance_id,
                total_kv_tokens=inst.kv_blocks * inst.block_size,
                used_tokens=inst.blocks_used() * inst.block_size,
                tp=inst.tp,
            )
            for inst in self.instances
        ]
        sessions = (
            self.agent_proxy.held_session_infos()
            + self._generate_status_session_infos()
            + self._unplaced_session_infos()
        )
        return instances, sessions

    def _session_tick_would_act(self) -> bool:
        """Whether this tick is worth aligning the fleet for."""
        instances, sessions = self._session_snapshot()
        return self.agent_proxy.scheduler.peek_wants_tick(instances, sessions)

    def _apply_deferred_hang_mode(self, deferred: list[int]) -> None:
        """`ThunderAgentScheduler.hang_generate_mode` for a session that was
        only marked, not hung, because its turn was still generating.

        `deferred` (PSRL-faithful) does nothing further here: the mark takes
        effect on its own at the turn's natural end (`AgentProxy.accept`).
        `abort` goes further than PSRL, preempting the request immediately
        and force-parking it, which is why it is off by default (off on
        `PassthroughScheduler` and `ThunderAgentScheduler`'s own default).
        """
        mode = getattr(self.agent_proxy.scheduler, "hang_generate_mode", "deferred")
        if mode != "abort" or not deferred:
            return
        deferred_set = set(deferred)
        for inst in self.instances:
            victims = [r for r in (*inst.waiting, *inst.running) if r.rid in deferred_set]
            if not victims:
                continue
            inst.cancel(victims, keep_tokens=True, requeue=False)
            for req in victims:
                traj = self.inv.trajectories[req.rid]
                traj.begin_tool_call(self.t)
                self.agent_proxy.accept(traj)
                if self.telemetry.turns:
                    self.telemetry.write_request("park", self.t, req)

    def _refresh_agent_proxy_entry(self, queue: list[QueueEntry]) -> None:
        """Replace `agent_proxy`'s one queued entry with its current answer.

        This is a refresh, not a fleet invalidation. The proxy mutates nothing
        to produce its answer, so `rollback` is a pointer clear and only its
        own entry is replaced; every other participant's entry is live and is
        left alone.

        Two callers need it. After `_collect` may have parked a trajectory via
        `_park_for_tool_call`, a later-parking, sooner-firing call changes the
        proxy's "nearest pending call" answer. After a skipped tick re-arms
        `_next_tick`, the answer changed by construction. In both cases the
        proxy's superseded entry must be removed rather than left to be noticed
        later: the loop relies on "an entry in the queue is live", so a pop
        needs no second opinion.

        No alignment: the proxy stores absolute times and has no clock to move.
        No fleet rollback either -- nothing on an instance can be stale because
        of a park or a skipped tick.
        """
        self.agent_proxy.rollback()
        _drop_entries(queue, self.agent_proxy.kind)
        event = self.agent_proxy.speculate(self.rollout_version)
        if event is not None:
            heapq.heappush(queue, (event.t, self.agent_proxy.kind, self.agent_proxy.cid))

    def _drop_reason_for_complete(self, group: list[Request]) -> str:
        """Why a policy's `on_group_complete` refused this finished group.

        `CompleteAction` carries no reason, so a policy with a more specific
        cause (verl-legacy's queue overflow) opts in via `drop_reason_for_complete`.
        Everything else defaults to the generic L3 sampling-layer cause.
        """
        hook = getattr(self.policy, "drop_reason_for_complete", None)
        return hook(group) if callable(hook) else "l3_stale"

    def _observe_completion(self, req: Request) -> None:
        """Offer a finished trajectory to a strategy that implements `observe_completion`.

        A capability probe rather than a protocol method, so a strategy that does
        not learn from completions is never asked.
        """
        observe = getattr(self.router.strategy, "observe_completion", None)
        if callable(observe):
            observe(req)

    def _observe_train_cycle(self) -> None:
        """Tell a strategy that implements `observe_train_cycle` that a weight version was published.

        Called from `_publish_weights`, which is where the staleness clock ticks.
        """
        observe = getattr(self.router.strategy, "observe_train_cycle", None)
        if callable(observe):
            observe(self.train_version, self.t)

    def _discard(
        self,
        reqs: list[Request],
        grant_replacements: bool = True,
        group_reasons: dict[int, tuple[str, bool]] | None = None,
    ) -> None:
        """Drop requests, widening to whole prompt groups.

        A group that loses one response can never be consumed, so its surviving
        siblings would hold KV for the rest of the run. Dropping the group keeps
        the invariant that everything in flight is still trainable.

        Args:
            reqs: Requests to remove.
            grant_replacements: Whether `policy.replacement_groups_on_drop` may
                credit dataset replacements for the dropped groups.
            group_reasons: group_id -> (drop_reason, retry). A sibling widened in by
                `_expand_to_groups` shares its group's reason, since it is removed
                for the same cause even though it never matched a `Cancel` itself.
        """
        seen: set[int] = set()
        unique_reqs: list[Request] = []
        for req in self._expand_to_groups(reqs):
            if id(req) in seen:
                continue
            seen.add(id(req))
            unique_reqs.append(req)

        dropped_groups = {req.group_id for req in unique_reqs}
        committed = [req for req in unique_reqs if self.inv.is_admitted(req.group_id)]
        self.policy.on_discard(committed, self._state())
        for group_id in dropped_groups:
            self._ledger.drop(group_id)

        # Take the dropped requests out of the router queue first. A queued
        # request is inflight but sits on no instance, so the per-instance
        # cancel below would skip it and a later dispatch would place work the
        # simulator has already written off.
        self.router.remove(unique_reqs)
        self.router.release_group_pins(dropped_groups)

        reasons = {gid: pair[0] for gid, pair in (group_reasons or {}).items()}
        # The containers in one call, so a response cannot be left in two of
        # them. Returns the subset that was in flight, which is exactly the set
        # whose KV still has to be released below -- `Inventory` knows nothing
        # about instances.
        to_cancel = self.inv.drop(unique_reqs, reasons)
        for req in unique_reqs:
            # One layer up from the trajectory entry `drop` removed: a
            # still-parked trajectory is also registered with the agent proxy,
            # which has no other way to learn this rid was written off.
            # A non-agentic request was never registered with the proxy, and emitting
            # here regardless would log a spurious all-zero row for every such drop.
            was_agentic_session = req.rid in self.agent_proxy.sessions
            self.agent_proxy.discard(req.rid)
            if was_agentic_session:
                self._emit_agent(self.t)
            reason, retry = (group_reasons or {}).get(req.group_id, ("l2_cancel", False))
            self.telemetry.write_request("drop", self.t, req, drop_reason=reason, retry=retry)
        if to_cancel:
            for inst in self.instances:
                inst.cancel(
                    [r for r in to_cancel if r.instance_id == inst.instance_id],
                    keep_tokens=False,
                )
        groups = [
            [req for req in unique_reqs if req.group_id == group_id]
            for group_id in dropped_groups
        ]
        if grant_replacements:
            self._grant_drop_replacements(groups)
        self._stage()

    def _grant_drop_replacements(self, groups: list[list[Request]]) -> None:
        """Credit policy-requested dataset replacements exactly once per group.

        This is a flow credit, not an admission decision: a policy that expires
        work permanently (ROLL) would otherwise shrink the dataset in flight for
        the rest of the run, because nothing else re-opens ingress for a group
        that was dropped rather than consumed.
        """
        if not groups:
            return
        self._ingress_group_credits += self.policy.replacement_groups_on_drop(
            groups,
            self._state(),
        )

    def _apply_cancels(self, cancels: list[Cancel]) -> None:
        """Drop cancelled groups and credit one replacement per non-DROP action."""
        actions = {cancel.group_id: cancel.action for cancel in cancels}
        explicit_reasons = {cancel.group_id: cancel.reason for cancel in cancels if cancel.reason is not None}
        live = [
            req
            for group_id in actions
            for req in (*self.inv.inflight, *self.inv.ready)
            if req.group_id == group_id
        ]
        if not live:
            return
        inflight_group_ids = {req.group_id for req in self.inv.inflight}
        group_reasons: dict[int, tuple[str, bool]] = {}
        for group_id, action in actions.items():
            retry = action is CancelAction.RETRY_FROM_SCRATCH
            if group_id in explicit_reasons:
                reason = explicit_reasons[group_id]
            elif group_id in inflight_group_ids:
                reason = "l2_cancel"
            else:
                reason = "l3_stale"
            group_reasons[group_id] = (reason, retry)
        # L2 action semantics own the credit, so bypass the policy drop hook.
        self._discard(live, grant_replacements=False, group_reasons=group_reasons)
        self._ingress_group_credits += sum(
            1 for action in actions.values() if action is not CancelAction.DROP
        )

    def _expand_to_groups(self, reqs: list[Request]) -> list[Request]:
        """Add every still-live sibling of the given requests."""
        if self.cfg.group_size == 1:
            return list(reqs)
        wanted = {req.group_id for req in reqs}
        pending = [req for gid in wanted for req in self.inv.pending.get(gid, ())]
        staged = [req for gid in wanted for req in self.inv.staged.get(gid, ())]
        live = [
            req for req in (*self.inv.inflight, *self.inv.ready) if req.group_id in wanted
        ]
        return [*reqs, *pending, *staged, *live]

    def _is_rollout_cross_instance(self, event: EngineEvent) -> bool:
        """Whether this event can move work between instances.

        A preemption frees its victim's blocks, so it is one of the three
        moments the router can place something new. It only becomes a *global*
        event when an instance's queue has run deeper than
        `max_waiting_after_preempt` and work is about to leave it, which is
        vLLM's own `preemption_notification_threshold` rule. Below the
        threshold the victim is requeued locally and no other instance needs
        to be told, which is the common case and must stay cheap: there were
        2122 preemptions in the matched run against 404 aborts.
        """
        if self.router.max_waiting_after_preempt is None:
            return False
        if not event.preempted:
            return False
        return (
            self.instances[event.instance_id].n_waiting
            > self.router.max_waiting_after_preempt
        )

    def _rollback_rollout_fleet(self) -> None:
        """Discard every rollout instance's outstanding speculation.

        Every undecided event has an open undo log, so there is nothing here to
        salvage: that became a guarantee when `undoable_events` was deleted, and
        `advance_to`, the one advance that commits without a log, never leaves a
        speculation behind for this to find.
        """
        for comp in self._rollout_components:
            if comp.has_speculation:
                comp.rollback()

    def _align_rollout_instances(self, t: float) -> None:
        """Advance every lagging instance to a common global time.

        Alignment is a committed advance, so any undo log still open is closed
        first. `advance_to` would otherwise record committed mutations into a
        log belonging to an event that has already been decided. Another
        instance may complete at exactly the alignment time. That completion
        is committed too and must be collected rather than discarded.

        Instances whose clock is already past ``t`` (possible when selective
        undo left a committed advance in place) are left alone and the global
        clock is widened to include them.
        """
        self.t = max(self.t, t)
        for comp in self._rollout_components:
            # Through the component, not the engine: closing a log behind a
            # component's back would leave it holding an event it can no longer
            # take back.
            comp.commit()
        for inst in self.instances:
            if inst.t_local > t:
                self.t = max(self.t, inst.t_local)
                continue
            extra_done, _ = inst.advance_to(t, self.rollout_version)
            if extra_done:
                self._collect(extra_done)
            # No forced snap: `advance_to` already executes the work and moves the
            # clock, and it overshoots rather than skipping a step that does not
            # fit. Snapping here is what let an instance with pending work lose
            # whole steps while its clock kept advancing.

    def _rollback_rollout_fleet_and_align(
        self,
        queue: list[QueueEntry],
        t: float,
    ) -> None:
        """Take back every rollout instance's speculation, drop the queue, and align clocks.

        The fleet, and only the fleet, is rolled back. Something was placed, or
        is about to be, and placement is what makes a rollout instance's answer
        wrong: it ran ahead on a batch that is no longer the batch it will have.
        Once they are taken back, every queued entry is stale -- a rollout
        entry was derived from the undone state, and the singletons' entries
        are dropped with them -- so `queue.clear()` is cheaper and safer than
        filtering. `speculate` is idempotent, so the caller's reseed re-derives
        the singletons' entries unchanged.

        This method does **not** reseed. It leaves the fleet committed and
        aligned, with an empty queue, and the caller chooses what happens next:
        `_seed_events` to continue, or leave the loop (training `return`,
        batch-ready `break`, or the pause, which rolls the fleet back without
        calling this method and aligns nothing). Neither singleton is rolled back here.
        See `_refresh_agent_proxy_entry` for the one that can also go stale, and
        `TrainingSystem.has_speculation` for why the other never does.

        Alignment belongs to this scope for the same reason the rollback does:
        producing a rollout event moves `t_local`, so after taking the events
        back the fleet is scattered across different instants and the router is
        about to read across it. The agent proxy stores absolute times and has
        no clock to move, which is why its refresh is a pointer clear.
        """
        self._rollback_rollout_fleet()
        queue.clear()
        self._align_rollout_instances(t)

    def _seed_events(self, queue: list[QueueEntry]) -> None:
        """Ask every participant what fires next and put its answer in the queue.

        No bound is passed, so nobody runs on: seeding rebuilds the queue from
        empty, and a bound read off a half-rebuilt queue would let whichever
        instance was asked first race ahead of one not yet asked.

        Idempotent for a participant whose state was not touched -- `speculate`
        returns its outstanding event rather than producing another -- so a
        reseed after `_rollback_rollout_fleet_and_align` cleared the queue, or
        the reseed that opens a resumed loop after a pause, puts the survivors
        back unchanged.
        """
        assert not queue, "The queue must be empty before seeding."
        for comp in self.components.values():
            event = comp.speculate(self.rollout_version)
            if event is not None:
                heapq.heappush(queue, (event.t, comp.kind, comp.cid))

    def _batch_bound(self, queue: list[QueueEntry]) -> QueueEntry:
        """The bound for a run of iterations: the queue top, or the pause target when that is nearer.

        A run of iterations commits only events earlier than its bound, so this keeps every
        instance from committing work past a target. Batching does not change results, so a
        tighter bound changes nothing either.
        """
        top = queue_top(queue)
        if self._pause_target == math.inf:
            return top
        return min(top, (self._pause_target, ComponentKind.AGENT_PROXY, _PAUSE_ENTRY_ID))

    def _run_engine(self, resume: bool = False) -> bool:
        """
        Unified engine loop driving every component in global time order.

        Every participant is in `self.components`, keyed by the `(kind, cid)` a
        queue entry carries, and each contributes at most one speculative event
        at a time: one `RolloutComponent` per fleet member, tagged with that
        instance's own id, plus the two singletons, whose entries use a fixed
        placeholder id of 0. All three implement `Component`
        (`component/base.py`): speculate, then commit or roll back. So the loop
        always commits whichever has the earliest pending event and asks it (or,
        in the broadcast cases below, every instance) to produce its next one.

        Undo scope is deliberately not uniform across the three kinds:
        - An ordinary instance completion with nothing dispatchable: nobody else
          is touched (cheap path).
        - An instance completion that parks a trajectory (`_park_for_tool_call`
          inside `_collect`): only the agent proxy's entry is refreshed
          (`_refresh_agent_proxy_entry`) -- parking never reaches the router, so no
          instance's speculation can be wrong because of it.
        - An instance completion that makes something dispatchable, or
          `agent_proxy`'s own event firing (a tool call actually returned,
          which does reach the router): every instance is undone and realigned
          (broadcast).
        - `training_system`'s event firing: every instance is rolled back and
          realigned, `agent_proxy`'s pointer is dropped, and the step publishes
          and reports itself (`_finish_training`) before the loop returns.
        - A pause at `_pause_target`: every outstanding speculation is rolled
          back and nothing is aligned, so the resumed loop reseeds from the
          committed state.

        No parameters. It used to take two, and both were already determined by
        state:

        - `deadline` duplicated the training system's own queue entry, which
          `_seed_events` pushes whenever a step is running. The loop pops that
          entry and the training branch below now does the step's own work, so
          there is nothing left for the caller to pass in.
        - `stop_on_batch` was exactly "no training step is running". Measured
          over 1058 calls across the test suite: never once did the flag differ
          from `training_system.is_idle`. It could not -- stopping for a ready
          batch while a step is in progress would be pointless, since `start`
          refuses a second one, and the only caller that passed False was the
          one that had just started a step. The condition now also excludes a
          consumed batch still waiting for training's GPUs to wake.

        Returns when a batch is worth taking, when the training step publishes,
        when the queue drains, or when the next event is later than the pause
        target. The caller's loop decides what to do next. An empty queue is not
        an error, it means every participant is idle and the caller should stage
        more work.

        Args:
            resume: Whether this call continues a loop that paused at the target.

        Returns:
            bool: True when it paused inside the loop at `_pause_target`, False
                when it left for any other reason.
        """
        queue: list[QueueEntry] = []
        # A pause return makes the queue top the earliest future row instant. Any other
        # return leaves it None, so the caller falls back to the committed-clock floor.
        self._agent_floor = None

        # A resume continues a loop that already did both, so neither runs again.
        if not resume:
            # Place whatever is waiting before seeding. Entry to the engine loop is
            # a committed point, and without this an instance that went idle while
            # the router still held work would seed no event at all and the run
            # would spin to a false livelock.
            self._dispatch_router()

            # Telemetry reflects committed state only. Log it here, before any
            # `speculate` call below has a chance to mutate step_stats / occupancy
            # for an event that may still be undone.
            self.telemetry.sync_all(self.instances)

        # Seed: every participant produces its first event.
        self._seed_events(queue)

        while queue:
            if queue[0][0] > self._pause_target:
                # Everything at or before the target is committed. What was produced past it is
                # taken back, and nothing is aligned, so the run continues as if never stopped.
                self._agent_floor = queue[0][0]
                self._rollback_rollout_fleet()
                self.agent_proxy.rollback()
                return True

            t_event, kind, extra = heapq.heappop(queue)

            # --- The training step's deadline fired: publish and report it ---
            if kind is ComponentKind.TRAINING_SYSTEM:
                step = self.training_system.step
                assert step is not None and step.deadline == t_event, (
                    f"the training system's queue entry at t={t_event} does not match its "
                    f"step ({step and step.deadline}). An entry outlived the step it "
                    "was pushed for."
                )
                self._rollback_rollout_fleet_and_align(queue, t_event)
                # Not a proxy refresh. A finished training step changes nothing
                # about when a tool call returns -- which is why the targeted
                # `_refresh_agent_proxy_entry` exists and this branch does not call
                # it. This is bookkeeping for the loop leaving: `queue` below is
                # a local, so it dies here, and with it every entry that could
                # ever have decided the proxy's outstanding speculation.
                #
                # Measured as not load-bearing: removing it leaves three event
                # traces and 65 tests unchanged, because the next `_seed_events`
                # re-derives the answer through `speculate` anyway. Kept for the
                # reason `AgentProxy.discard` clears the same pointer -- a
                # component should not report an outstanding event once the only
                # thing that could decide it is gone.
                self.agent_proxy.rollback()
                self.training_system.commit()
                self.telemetry.sync_all(self.instances)
                self._finish_training(step)
                return False

            # --- Agent proxy entry: a tool call fired, or a scheduler tick is due ---
            if kind is ComponentKind.AGENT_PROXY:
                current = self.agent_proxy.speculate(self.rollout_version)
                assert current is not None and current.t == t_event, (
                    f"the agent proxy's queue entry at t={t_event} does not match its "
                    f"outstanding event ({current and current.t}). "
                    "`_refresh_agent_proxy_entry` replaces the entry it supersedes, so an "
                    "entry reaching here is live."
                )
                if current.kind is AgentEventKind.SESSION_TICK:
                    # A tick that could not act is skipped before any alignment.
                    # Aligning is not free: it drags every instance to this
                    # instant and truncates the batching in progress, which on
                    # the aligned SWE-gym run is worth about 12% of span on its
                    # own. So the cheap read decides whether to pay for the
                    # authoritative one (`SessionScheduler.peek_wants_tick`).
                    if not self._session_tick_would_act():
                        # From `t_event`, not `self.t`: a skipped tick never
                        # aligns the fleet, so the global clock can still be
                        # behind this event, and basing the next tick on it
                        # would schedule one already in the past and spin.
                        self.agent_proxy.arm_tick(t_event + self._session_tick_interval_s)
                        # No fleet work happened, so the queue keeps every other
                        # participant's entry. `_refresh_agent_proxy_entry` rebuilds
                        # it in place with this component's new tick time.
                        self._refresh_agent_proxy_entry(queue)
                        continue
                # Either event can put work in front of the router: a tool call
                # resumes a request, a tick can continue a hung one. The fleet
                # is rolled back either way, same as any other dispatchable
                # completion, which is the difference from parking, which never
                # reaches the router.
                self._rollback_rollout_fleet_and_align(queue, t_event)
                self.telemetry.sync_all(self.instances)
                if current.kind is AgentEventKind.SESSION_TICK:
                    self._session_tick(t_event)
                else:
                    self._resume_from_tool_call(t_event)
                # Dispatch, but do not stage. Neither event is an admission
                # trigger: a tool call hands back work that was admitted long
                # ago, and a tick only continues sessions already admitted, so
                # there is no reason for either to pull new groups off the
                # dataset. The call that used to be here could not do anything
                # anyway -- `_stage` drains the ingress credit to zero every
                # time it runs, every grant is followed by a completion event
                # that drains it, and completions vastly outnumber tool-call
                # returns. Measured over 274 of these across six
                # configurations, one of them with twelve real drops granting
                # replacement credit: the credit was available zero times and
                # nothing was ever staged.
                self._dispatch_router()
                self._seed_events(queue)
                continue

            # --- Coordinator: a sleep or wake finished ---
            if kind is ComponentKind.COORDINATOR:
                # A transition completion changes which instances may serve, so the
                # fleet is settled to this instant before anything is placed on it.
                self._rollback_rollout_fleet_and_align(queue, t_event)
                self.coordinator.commit()
                for resource in sorted(self.coordinator.last_ready):
                    self.telemetry.write_lifecycle(
                        t_event,
                        resource,
                        self.coordinator.lifecycle_of(resource),
                        t_event,
                    )
                if (
                    self._pending_step is not None
                    and self.training_role in self.coordinator.last_awake
                ):
                    # A wake with no batch waiting has no step to begin. Only the pending step
                    # `_start_training` left behind starts work.
                    self._begin_training_step()
                self.telemetry.sync_all(self.instances)
                self._maybe_elastic("commit")
                # A newly awake instance is capacity the router can use now. No staging:
                # a wake creates no admission credit, so it cannot pull a new group.
                self._dispatch_router()
                self._seed_events(queue)
                continue

            # kind is ComponentKind.ROLLOUT_INSTANCE
            iid = extra
            comp = self._rollout_components[iid]
            inst = comp.backend
            # Idempotent, so this re-ask returns the event the popped entry was
            # pushed for rather than producing another.
            event = comp.speculate(self.rollout_version)
            assert event is not None and event.t == t_event, (
                f"instance {iid}'s queue entry at t={t_event} does not match its "
                f"outstanding event ({event and event.t}). An entry outlived the "
                "speculation it was pushed for."
            )

            # --- Cross-instance event: commit on owning instance and align others ---
            cross_instance = self._is_rollout_cross_instance(event)
            if cross_instance:
                # The event is already committed on `inst` at t_event. The clock
                # has to move before the others are aligned to it, otherwise
                # `_align_rollout_instances` would assert against a stale global time.
                self.t = max(self.t, t_event)
                comp.commit()
                self._rollback_rollout_fleet_and_align(queue, t_event)
                self.telemetry.sync_all(self.instances)
                # An instance whose queue has run past the threshold hands its
                # preempted overflow back, and the router re-places it. This is
                # the only path by which work crosses instances mid-generation.
                reclaimed = self.router.reclaim_preempted(self.t)
                if reclaimed:
                    self._dispatch_router()
                    self.telemetry.sync_all(self.instances)
            else:
                # Event is committed. Update global clock and close its undo
                # log, so a later router dispatch can tell a live speculative
                # event from a finished one.
                self.t = max(self.t, t_event)
                comp.commit()
                self.telemetry.sync(inst)

            # --- Process completions ---
            if event.kind.name == "REQUEST_COMPLETE" and event.completed:
                self._collect(event.completed)
                # Targeted refresh: cheap regardless of whether anything in
                # `event.completed` actually parked.
                self._refresh_agent_proxy_entry(queue)

                # Worth stopping for a batch only while no step is running and no
                # consumed batch is still waiting for training's GPUs: `start` refuses a
                # second step, so a batch taken now could not be trained on anyway.
                if self._pending_step is None and self.training_system.is_idle:
                    if self._next_batch(consume=False) is not None:
                        if not cross_instance:
                            self._rollback_rollout_fleet_and_align(queue, t_event)
                        # The batch that is about to be consumed already left every
                        # instance it ran on (it is sitting in `ready`/`pending`), so a
                        # reshape here can only touch unrelated, still-resident requests
                        # on other instances -- safe to decide the next round's shape
                        # right as this one ends, which is exactly when a drained
                        # instance is most likely to exist.
                        if self._multi_tp:
                            self._maybe_elastic("mid_round")
                        self.telemetry.sync_all(self.instances)
                        # Leaving the loop: the queue below is about to die and
                        # the fleet was already rolled back above. Retract the
                        # proxy's pointer too, so no component reports an event
                        # whose only deciding queue no longer exists. Same
                        # bookkeeping as the training branch.
                        self.agent_proxy.rollback()
                        break

                    self.policy.on_batch_unavailable(self._state())

                # A completion frees KV, which is one of the three moments the
                # router can place work, and it can also release policy
                # capacity. Breaking out for either is required: gating on the
                # quota alone would leave a non-empty router queue untouched
                # whenever the policy is saturated, even though this very
                # completion just made room on an instance.
                if self.router.has_dispatchable() or self._ingress_group_credits > 0:
                    if not cross_instance:
                        self._rollback_rollout_fleet_and_align(queue, t_event)
                    # A completion already aligned every instance and drained the undo
                    # log here, which is exactly the precondition a serving switch needs
                    # (every awake instance's resident count is a committed value, not a
                    # speculative one). Checked before dispatch so a merge this call
                    # produces can receive the very work `_dispatch_router` is about to
                    # place below.
                    if self._multi_tp:
                        self._maybe_elastic("mid_round")
                    self.telemetry.sync_all(self.instances)
                    if not self._stage():
                        self._dispatch_router()
                    self._seed_events(queue)
                    continue

            if cross_instance:
                self._seed_events(queue)
                continue

            # --- Produce next event from this instance ---
            # Bounded by whatever is nearest-pending elsewhere, which is what lets
            # this component commit the run of iterations in between on its own:
            # every one of them would have been popped next anyway, in the same
            # order, so nothing but the per-event occupancy sample differs.
            next_event = comp.speculate(self.rollout_version, self._batch_bound(queue))
            if comp.batched_through is not None:
                self.t = max(self.t, comp.batched_through)
                # Leave out the trailing row, which belongs to the pending event.
                self.telemetry.sync(inst, stats_upto=comp.batched_stats)
            if next_event is not None:
                heapq.heappush(queue, (next_event.t, comp.kind, comp.cid))

        # --- Finalize: settle every instance at the stop time ---
        # Only one case left: the training branch above returns rather than
        # breaking, because it aligns to its own deadline instead.
        #
        # Every participant's speculation must have been decided, whether the
        # loop drained the queue or left early for a ready batch with entries
        # still in it. A component that still claims one means its entry was
        # lost, and the alignment below would commit work nobody accepted.
        assert not any(comp.has_speculation for comp in self.components.values()), (
            "a component still reports a speculation after the loop stopped"
        )
        self._align_rollout_instances(self.t)
        self.telemetry.sync_all(self.instances)
        return False

    def _publish_weights(self) -> None:
        """Publish the finished training step, hand the shared GPUs back, and pause generation
        as the policy directs.

        `train_version` advances here, after recompute/train/sync actually finished. The
        policy's publish hook runs first, then the sleeping instances wake while the
        instances that never stopped load the new weights in place, in-flight work is
        interrupted if the policy's pause mode is `abort`, unstarted staged groups are
        rebased, and one new dataset batch opens -- unless this was the last training step,
        in which case there is nothing left to overlap the new batch with.
        """
        previous_rollout_version = self.rollout_version
        self._last_publish_t = self.t
        self.train_version += 1
        self._apply_cancels(self.policy.on_publish(self.train_version, self._state()))
        self._observe_train_cycle()
        self.policy.on_train_version_advance(self.train_version, self._state())
        self.rollout_version = self.policy.rollout_version_after_train(self._state())
        weights_changed = self.rollout_version != previous_rollout_version
        pause_mode = self.policy.pause_mode(self._state())
        if pause_mode not in get_args(PauseMode):
            raise ValueError(
                f"Unsupported pause mode {pause_mode!r} from policy {self.policy.name!r}, "
                f"expected one of {get_args(PauseMode)!r}."
            )
        if weights_changed and self.inv.staged:
            staged = [req for group in self.inv.staged.values() for req in group]
            for req in staged:
                assert req.generated == 0
                req.v_traj = self.rollout_version
            self.router.rekey(staged)
        # The GPUs come back before staging, so the partials this publish returns and the
        # batch it unlocks are both queued before either is placed, and the version-ordered
        # queue decides between them.
        self._restore_rollout_gpus(weights_changed)
        if weights_changed and pause_mode == "abort" and self.inv.inflight:
            aborted: list[Request] = []
            for inst in self.instances:
                # A sleeping instance was emptied when training took its GPUs, so only the
                # ones still serving have anything to interrupt.
                if self.coordinator.is_routable(inst.instance_id):
                    aborted.extend(inst.abort_all(requeue=False))
            self.router.enqueue(aborted, self.t)
            # What was actually interrupted, which is not `self.inv.inflight`. A
            # weight update reaches requests resident on an instance and nothing
            # else: one waiting in the router was never generating, and one
            # parked for a tool call left its instance when its turn ended
            # (`_retire`), so it lives on the agent proxy and its call keeps
            # running across the update. Passing the whole of `inflight` told
            # the policy those two classes had been interrupted as well -- and
            # when the only thing in flight is a parked trajectory, `abort_all`
            # returns nothing while the hook still fired.
            self.policy.on_interrupt(aborted, self._state())
            self.telemetry.emit_instance_all(self.instances)
            self.telemetry.emit_gateway(self.t, self.router, self.instances)
        if weights_changed and self.cfg.weight_load_time > 0:
            # Only the instances that kept serving pay this here. A woken one already paid
            # it inside its wake, so bumping its clock too would charge the load twice.
            pause_until = self.t + self.cfg.weight_load_time
            for inst in self.instances:
                # A tenant the assignment dropped has no lifecycle to read and never serves.
                if not self.coordinator.is_awake(Role(RoleKind.ROLLOUT, inst.instance_id)):
                    continue
                inst.t_local = max(inst.t_local, pause_until)
            self.telemetry.emit_instance_all(self.instances)
            # No dispatch here: `_stage` below enqueues the batch this update
            # unlocks and dispatches once, so both cohorts are in the queue
            # together. SMG polls its routing loop every 500 ms and the matched
            # run shows them arriving within one tick, reaching 444 = 256 newly
            # unlocked + 188 aborted before placing any of them. Placing the
            # aborted set first empties the queue before the new batch exists,
            # which leaves the version-layered priority nothing to arbitrate.
        # No next training step to overlap with after the last publish, so
        # granting another batch here would admit work nothing will ever
        # consume — the real PSRL loop never requests a buffer past its last
        # step either.
        if self.train_version < self.cfg.n_versions:
            self._grant_ingress_credits(self.cfg.batch_size)
        # `_stage` dispatches only when it enqueued something, so keep the
        # fallback for an externally configured zero-credit update.
        if not self._stage():
            self._dispatch_router()
        self._emit_inventory()

    def _train_cycle(
        self,
        sequence_lengths: tuple[int, ...],
    ) -> tuple[TrainingCostEstimate, TrainingWorkload, float, float]:
        """
        Price one training step: latency plus memory, the workload priced, sync time, and recompute time.

        Shared by `_start_training` and `SchedulingRuntime.cycle_time`, so the two accountings
        cannot drift.

        Returns:
            tuple[TrainingCostEstimate, TrainingWorkload, float, float]: The latency and memory
                estimate, the `TrainingWorkload` it was priced on, the sync time, and the recompute
                time, in seconds.
        """
        training_workload = TrainingWorkload(
            sequence_lengths=sequence_lengths,
            micro_batch_size=self.cfg.training_micro_batch_size,
            max_tokens_per_microbatch=self.cfg.training_max_tokens_per_microbatch,
            schedule=self.cfg.training_schedule,
            recompute=self.cfg.activation_recompute,
            optimizer=self.cfg.training_optimizer,
        )
        training_estimate = self.training_cost.estimate(
            training_workload,
            self.training_parallelism,
        )
        weight_sync = self.policy.will_sync_after_train(self._state())
        sync_time = self.sync_cost.sync_time(self.cfg.n_instances) if weight_sync else 0.0
        recompute_time = self.recompute_cost.recompute_time(
            training_workload,
            self.training_parallelism,
        )
        return training_estimate, training_workload, sync_time, recompute_time

    def _consume_batch(self, batch: list[Request]) -> None:
        """Take `batch` out of inventory: it belongs to training now.

        Separate from pricing and from running the step, because this is the
        part that has to happen at the moment a batch becomes takeable, while
        the rest happens around the training step itself. Keeping it whole is
        what lets that move.

        Every list a consumed request could still be reachable through is
        cleared here, which is the point: after this, nothing but `consumed`
        refers to it, so no later dispatch or batch attempt can select it twice.
        """
        consumed_ids = self.inv.consume(batch, self.train_version)
        for group_id in consumed_ids:
            self._ledger.drop(group_id)
        # A consumed group is finished with its instance, so its sticky pin is
        # released. SMG drops the pin when the group's last request retires.
        # Holding it would let a repeating workload be pinned by a group that
        # no longer exists.
        self.router.release_group_pins(consumed_ids)
        for req in batch:
            self.telemetry.write_request("consume", self.t, req)
        self._emit_inventory()

    def _start_training(self, batch: list[Request]) -> None:
        """Take `batch` out of inventory and ask the coordinator for training's GPUs.

        Pricing waits for those GPUs: the step's clock must start when the work can begin,
        not while the rollout instances sharing them are still releasing KV. When training
        already serves, the step begins here. Otherwise the coordinator's wake completion
        calls `_begin_training_step`.

        Rollout keeps the previous `rollout_version` until train+sync finish, and the
        policy decides at publish which live groups the new version makes worthless.
        """
        taken_at = self.t
        dropped_before = len(self.inv.dropped)
        assert self._pending_step is None and self.training_system.is_idle, (
            "A batch was taken while another was still waiting for training's GPUs."
        )
        self._consume_batch(batch)
        self._maybe_elastic("training_start")

        training = self.training_role
        transition, aborted = self._training_take(training)
        self._pending_step = _PendingStep(
            batch=batch,
            taken_at=taken_at,
            dropped_before=dropped_before,
            n_interrupted=len(aborted),
            interrupted_reprefill_tokens=sum(req.ctx for req in aborted),
        )
        if transition is not None:
            self._apply_transition(transition, "training", aborted=aborted)
        self.telemetry.emit_instance_all(self.instances)
        self.telemetry.emit_gateway(self.t, self.router, self.instances)
        if self.coordinator.is_awake(training):
            self._begin_training_step()

    def _training_take(self, training: Role) -> tuple[Transition, list[Request]]:
        """The transition that gives training its GPUs, and the rollout work it evicts for them.

        Records what the publish owes back: the instances this put to sleep, and whether
        training itself had to be woken.
        """
        transition = self.coordinator.plan_serving(frozenset({training}))
        aborted: list[Request] = []
        for resource in sorted(transition.to_sleep):
            if resource.kind is not RoleKind.ROLLOUT:
                raise AssertionError(f"Training's wake tried to sleep non-rollout resource {resource}.")
            aborted.extend(self.instances[resource.index].abort_all(requeue=False))
        if aborted:
            self.router.enqueue(aborted, self.t)
            self.policy.on_interrupt(aborted, self._state())
        self._slept_for_training = frozenset(
            resource for resource in transition.to_sleep if resource.kind is RoleKind.ROLLOUT
        )
        self._woke_training = training in transition.to_wake
        return transition, aborted

    def _begin_training_step(self) -> None:
        """Price the pending batch and start its clock now that training has its GPUs."""
        pending = self._pending_step
        assert pending is not None, "A training step began with no batch waiting."
        self._pending_step = None

        sequence_lengths = tuple(self._training_sequence_length(req) for req in pending.batch)
        estimate, workload, sync_time, recompute_time = self._train_cycle(sequence_lengths)
        if (
            self.cfg.training_gpu_memory_bytes is not None
            and estimate.peak_memory_bytes > self.cfg.training_gpu_memory_bytes
        ):
            raise RuntimeError(
                f"Predicted training peak memory {estimate.peak_memory_bytes} exceeds configured "
                f"capacity {self.cfg.training_gpu_memory_bytes}."
            )

        # Sum the durations first, then add the clock. Float addition is not
        # associative, so `self.t + a + b` rounds differently from `self.t + (a + b)`.
        total_duration = estimate.latency_s + sync_time + recompute_time
        deadline = self.t + total_duration
        self.training_system.start(
            TrainingStep(
                batch=pending.batch,
                deadline=deadline,
                started_at=self.t,
                taken_at=pending.taken_at,
                dropped_before=pending.dropped_before,
                estimate=estimate,
                workload=workload,
                train_time=estimate.latency_s,
                sync_time=sync_time,
                recompute_time=recompute_time,
                total_tokens=sum(sequence_lengths),
                n_interrupted=pending.n_interrupted,
                interrupted_reprefill_tokens=pending.interrupted_reprefill_tokens,
            )
        )
        if hasattr(self.training_cost, "commit_step"):
            self.training_cost.commit_step(estimate)
        # Mirrors the deadline for `SchedulingRuntime.train_state`, which a
        # strategy forecasting the training pipeline reads. Cleared in
        # `_finish_training`.
        self._training_end = deadline

    def _restore_rollout_gpus(self, weights_changed: bool) -> None:
        """Give the resources back to rollout that training took for its step.

        The elastic seam is consulted first, so a plan opened here sees the placement as the
        step left it, before this publish hands anything back. Everything this step put to
        sleep is woken again unless the resulting set would not be resource-disjoint or would
        name a training role that is serving. A woken instance loads the published weights
        before it can serve, so that load is charged to its wake rather than to a fleet-wide
        clock bump. Instances that stayed awake are paused for the same load in
        `_publish_weights`.
        """
        self._maybe_elastic("publish")
        assignment = self.coordinator.assignment
        give_back = {self.training_role} if self._woke_training else set()
        slept = self._slept_for_training
        self._slept_for_training = frozenset()
        self._woke_training = False
        target = set(self.coordinator.placement.roles) - give_back
        for role in sorted(slept):
            if not assignment.is_placement_valid(target | {role}):
                continue
            target.add(role)
        transition = self.coordinator.plan(frozenset(target))
        load_s = self.cfg.weight_load_time if weights_changed else 0.0
        in_place = frozenset(
            resource
            for resource in assignment.rollout
            if load_s > 0 and resource not in transition.to_wake and self.coordinator.is_awake(resource)
        )
        self._apply_transition(
            transition,
            "publish",
            rollout_weight_load_s=load_s,
            weight_load=in_place,
        )
        self.telemetry.emit_instance_all(self.instances)
        self.telemetry.emit_gateway(self.t, self.router, self.instances)

    def _finish_training(self, step: TrainingStep) -> None:
        """The step's deadline fired: publish the new weights and report it.

        Called from `_run_engine`'s training branch, which has already taken the
        step off the component. Takes it as an argument rather than reading it
        back, because `commit` has cleared it by now -- the step is over.
        """
        self._publish_weights()
        self._training_end = None

        self.train_timestamps.append((step.started_at, self.t))
        self.train_peak_memory_bytes.append(step.estimate.peak_memory_bytes)
        self.telemetry.write_train(
            t=self.t,
            start=step.started_at,
            end=self.t,
            version=self.train_version,
            n_groups=len(step.batch) // self.cfg.group_size,
            group_size=self.cfg.group_size,
            n_reqs=len(step.batch),
            total_tokens=step.total_tokens,
            train_time=step.train_time,
            peak_memory_bytes=step.estimate.peak_memory_bytes,
            training_tp=self.training_parallelism.tp,
            training_pp=self.training_parallelism.pp,
            training_dp=self.training_parallelism.dp,
            training_cp=self.training_parallelism.cp,
            training_ep=self.training_parallelism.ep,
            micro_batch_size=step.workload.micro_batch_size,
            schedule=step.workload.schedule,
            activation_recompute=step.workload.recompute,
            sync_time=step.sync_time,
            recompute_time=step.recompute_time,
            n_inflight=len(self.inv.inflight),
            n_ready=len(self.inv.ready),
            n_pending=sum(len(group) for group in self.inv.pending.values()),
            n_dropped_step=len(self.inv.dropped) - step.dropped_before,
            extrapolation_notes=step.estimate.diagnostics.get("extrapolation_notes"),
        )
        self.policy.check_invariants(self._state())
        self._check_inventory()
        if self.train_version >= self.cfg.n_versions:
            self._drain_transitions()

    def _drain_transitions(self) -> None:
        """Finish every scheduled sleep or wake once no further version will be trained.

        The engine returns at the final publish, so without this the last handover would stay
        scheduled forever: the run's span would stop at the publish, a woken instance would
        never be recorded as available again, and its offline window would end at the wrong
        instant. Nothing is dispatched, because no work remains.
        """
        while (event := self.coordinator.speculate(self.rollout_version)) is not None:
            self.t = max(self.t, event.t)
            self.coordinator.commit()
            for resource in sorted(self.coordinator.last_ready):
                self.telemetry.write_lifecycle(
                    event.t,
                    resource,
                    self.coordinator.lifecycle_of(resource),
                    event.t,
                )
            self.telemetry.sync_all(self.instances)
        # A served instance may have been paused in place for the last weight load. Its own
        # clock already carries that pause, and the run is not over until it is done.
        for inst in self.instances:
            if self.coordinator.is_routable(inst.instance_id):
                self.t = max(self.t, inst.t_local)

    def _check_inventory(self) -> None:
        """Assert the inventory contract, once per training step.

        Delegated: the four properties and the measurements behind them live
        with the containers (`inventory.py`). What this layer supplies is the
        agent proxy's parked set, since a component is not a container.

        Per training step, not per event: the containers only change shape at
        admission, completion, consumption and discard, and a training step
        boundary is downstream of all four.
        """
        self.inv.check(parked=set(self.agent_proxy.pending) | set(self.agent_proxy.hung))

    def _result(self, livelocked: bool = False) -> SimResult:
        # The run is over, so no agent row can still arrive with an earlier instant.
        self.telemetry.flush_agent()
        engine = self._engine_time_split()
        route_decisions = (
            RouteDecisionStats(**self._route_decision_totals)
            if self._route_decision_totals["decisions"] or self._route_decision_totals["refused"]
            else None
        )
        return SimResult(
            consumed=self.inv.consumed,
            dropped=self.inv.dropped,
            dropped_reasons=self.inv.dropped_reasons,
            sim_time=self.t,
            versions_done=self.train_version,
            livelocked=livelocked,
            train_timestamps=self.train_timestamps,
            train_peak_memory_bytes=self.train_peak_memory_bytes,
            staleness_horizon=self.cfg.staleness_horizon,
            session_hangs=self._session_hangs,
            session_continues=self._session_continues,
            route_decisions=route_decisions,
            **engine,
        )

    def _engine_time_split(self) -> dict:
        """Fold the fleet's committed step stats into per-instance engine time.

        `step_stats` rows are appended only for committed events and truncated
        on undo, so this needs no bookkeeping of its own. Every quantity is
        measured per instance and then reduced to a mean and a standard
        deviation: the fleet runs in parallel, so a fleet-wide sum is larger
        than the span by about the fleet width and is not what an operator
        reads.
        """
        per_instance = []
        computed_tokens = 0
        for inst in self.instances:
            prefill_s = decode_s = prefill_step_s = 0.0
            asked = hit = 0
            prefill_steps = 0
            for stat in inst.step_stats:
                # `getattr` because a stale `srl/_engine_cpp*.so` predates the
                # field; a working tree can be newer than the build in place.
                dt_prefill = getattr(stat, "dt_prefill", 0.0)
                prefill_s += dt_prefill
                decode_s += stat.dt - dt_prefill
                asked += stat.n_prefill + stat.n_prefill_hit
                hit += stat.n_prefill_hit
                if dt_prefill > 0:
                    prefill_steps += 1
                    prefill_step_s += stat.dt
            computed = asked - hit
            computed_tokens += computed
            engine_s = prefill_s + decode_s
            per_instance.append(
                (
                    prefill_s,
                    decode_s,
                    prefill_s / engine_s if engine_s else 0.0,
                    prefill_step_s / prefill_steps if prefill_steps else 0.0,
                    prefill_s / prefill_step_s if prefill_step_s else 0.0,
                    hit / asked if asked else 0.0,
                    float(prefill_steps),
                )
            )

        def mean_std(values: list[float]) -> tuple[float, float]:
            if not values:
                return 0.0, 0.0
            mean = sum(values) / len(values)
            if len(values) < 2:
                return mean, 0.0
            return mean, statistics.stdev(values)

        columns = list(zip(*per_instance)) if per_instance else [()] * 7
        stats = EngineTimeStats(
            instances=len(per_instance),
            prefill_s=mean_std(list(columns[0]))[0],
            prefill_s_std=mean_std(list(columns[0]))[1],
            decode_s=mean_std(list(columns[1]))[0],
            decode_s_std=mean_std(list(columns[1]))[1],
            prefill_share=mean_std(list(columns[2]))[0],
            prefill_share_std=mean_std(list(columns[2]))[1],
            prefill_step_ms=1e3 * mean_std(list(columns[3]))[0],
            prefill_step_ms_std=1e3 * mean_std(list(columns[3]))[1],
            prefill_in_step=mean_std(list(columns[4]))[0],
            prefill_in_step_std=mean_std(list(columns[4]))[1],
            hit_rate=mean_std(list(columns[5]))[0],
            hit_rate_std=mean_std(list(columns[5]))[1],
            computed_tokens=computed_tokens,
            prefill_steps=mean_std(list(columns[6]))[0],
            prefill_steps_std=mean_std(list(columns[6]))[1],
        )
        return {"engine_time": stats if per_instance else None}

