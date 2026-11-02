"""The simulation driver: rollout generation interleaved with training.

This module provides the Simulator class that orchestrates the full RL
training loop using the event-driven architecture. It mirrors the sim_staleness
driver but with the multi-instance event coordinator infrastructure.
"""

from __future__ import annotations

import heapq
import math
from typing import get_args

from tqdm import tqdm

from ..component.agent import AgentProxy, Trajectory
from ..component.recompute.cost import FixedRecomputeCost, RecomputeCostModel
from ..component.base import Component, QueueEntry
from ..component.rollout.backend import (
    RolloutBackend,
    RolloutComponent,
    build_rollout_fleet,
    queue_top,
)
from ..component.rollout.engine import ComponentKind, EngineEvent, ReqStatus, Request
from ..component.rollout.engine.eviction import build_eviction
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
from ..telemetry.store import JsonlStore
from ..telemetry.writer import SimTelemetry
from ..workload.agentic import AgenticTrajectory
from .config import SimConfig, SimResult, clip_agentic_trajectory, clip_total_length
from .runtime import SchedulingRuntime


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
                also the model `Router` uses to price a hypothetical batch when
                `cfg.dynamic_parallel` is set (the router has no per-degree pricing yet, so this
                is a representative placeholder in that case, not a real per-slot model).
            rollout_costs: TP degree -> cost model, required instead of `rollout_cost` building
                any instances when `cfg.dynamic_parallel` is set. Must cover every degree in
                `cfg.dynamic_parallel.tp_degrees`.
        """
        self.rollout_cost = rollout_cost
        self.policy = policy
        self.policy.validate(cfg.batch_size, cfg.group_size, cfg.n_instances)
        self.workload = cfg.workload
        self.agentic_workload = cfg.agentic_workload
        self.cfg = cfg
        self.training_cost = training_cost or TrainingCostModel(
            FixedTrainingLatency(1.0),
            FixedTrainingMemory(0),
        )
        self.training_parallelism = TrainingParallelism(
            tp=cfg.training_tp,
            pp=cfg.training_pp,
            dp=cfg.training_dp,
            cp=cfg.training_cp,
            pipeline_layout=cfg.training_pipeline_layout,
        )
        self.sync_cost = sync_cost or FixedSyncCost(cfg.sync_time)
        # No recompute model means no log-prob pass is charged. A real PPO/GRPO
        # loop always has one, so an aligned run must pass one explicitly.
        self.recompute_cost = recompute_cost or FixedRecomputeCost(0.0)

        self.instances: list[RolloutBackend]
        """The rollout fleet, in whichever engine implementation `backend` resolved to.

        Empty while `cfg.dynamic_parallel` is set, until `SlotFleet` replaces it below.
        """
        self.instances, self._Request, self._backend = build_rollout_fleet(
            cfg, rollout_cost, backend
        )

        self.router = Router(
            strategy=build_strategy(cfg.routing_strategy, **cfg.routing_strategy_args),
            instances=self.instances,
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

        self._dynamic_fleet = None
        self._reshape_planner = None
        if cfg.dynamic_parallel is not None:
            self._dynamic_fleet, self._reshape_planner = self._build_dynamic_fleet(
                cfg, rollout_costs
            )
            self.instances = self._dynamic_fleet.instances

        bind_runtime = getattr(self.router.strategy, "bind_runtime", None)
        if callable(bind_runtime):
            bind_runtime(SchedulingRuntime(self))

        self.t: float = 0.0
        self.train_version: int = 0
        self.rollout_version: int = 0
        self.next_rid: int = 0
        self.next_group_id: int = 0
        self.inflight: list[Request] = []
        self._staged_groups: dict[int, list[Request]] = {}
        self._admitted_group_ids: set[int] = set()
        # A flow limit on dataset ingress, not a staleness bound. See `_stage`.
        self._ingress_group_credits = 0
        self._ingress_granted = 0
        self._ingress_cap = cfg.n_versions * cfg.batch_size if cfg.ingress_lifetime_cap else math.inf
        self._grant_ingress_credits(cfg.ingress_window_groups or self._default_ingress_groups(cfg))
        self.pending: dict[int, list[Request]] = {}
        """Finished responses whose group is not complete yet, by group id.

        A group is the unit of consumption, so a response waits here rather than
        entering `ready` where a policy could select it without its siblings.
        """
        self.ready: list[Request] = []
        self.ready_groups: list[list[Request]] = []
        self.consumed: list[Request] = []
        self.dropped: list[Request] = []
        self.dropped_reasons: list[tuple[Request, str]] = []
        """Parallel to `dropped`, since the reason lives here rather than on `Request`:
        a C++-backed request does not support new attributes."""
        self.trajectories: dict[int, Trajectory] = {}
        """rid -> the Trajectory wrapping that response, one entry per response ever
        staged, agentic or not. Lives here rather than on `Request` for the same reason
        as `dropped_reasons`: a C++-backed request does not support new attributes.

        `component.rollout.engine` never reads this -- it is Simulator-level
        bookkeeping, same layering `Trajectory` itself documents.
        """
        self.training_system = TrainingSystem()
        """The training-layer participant in `_run_engine`'s shared event queue.
        Idle (contributes nothing) until a `deadline=...` call starts it."""
        self.agent_proxy = AgentProxy()
        """The agent-layer participant in `_run_engine`'s shared event queue.
        Owns every `Trajectory` currently parked for a simulated tool call --
        always a subset of `self.trajectories`, never the other way around."""

        self.n_admitted: int = 0
        self.n_consumed: int = 0
        self.train_timestamps: list[tuple[float, float]] = []
        self.train_peak_memory_bytes: list[int] = []
        self._ledger = GroupLedger()
        self._training_end: float | None = None
        """Absolute time the in-progress training step publishes, `None` while idle.

        Set in `_start_training`, cleared in `_finish_training`. Read by
        `SchedulingRuntime.train_state` for a strategy forecasting the training pipeline.
        """

        # `cfg.log_telemetry=False` disables logging even if a `store` was
        # passed in. See `SimTelemetry` for the stream schemas and the
        # commit-only bookkeeping (all the logging logic lives there, not
        # here, so this class only ever calls high-level telemetry methods).
        self.telemetry = SimTelemetry(store, enabled=cfg.log_telemetry)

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
        written against, and these are the queue face. `SlotFleet` builds each
        slot's instance once for the whole run (a reshape changes only which are
        awake), so this list never has to be rebuilt.
        """
        self.components: dict[tuple[ComponentKind, int], Component] = {
            (c.kind, c.cid): c
            for c in (*self._rollout_components, self.training_system, self.agent_proxy)
        }
        """Every queue participant, keyed the way a queue entry identifies one.

        The three kinds differ in what they do when their event fires, and in
        what firing invalidates. They do not differ in how the loop asks.
        """

    def _build_dynamic_fleet(
        self, cfg: SimConfig, rollout_costs: dict[int, RolloutCostModel] | None
    ) -> tuple["SlotFleet", "ReshapePlanner"]:
        """Build the slot fleet and planner `cfg.dynamic_parallel` declares.

        Local import: the single-TP static path (`cfg.dynamic_parallel is None`, still the
        common case) must not pay for importing this package at all.
        """
        from .dynamic_parallel import SlotFleet, SlotTable, build_reshape_planner

        dp = cfg.dynamic_parallel
        if rollout_costs is None:
            raise ValueError("cfg.dynamic_parallel requires Simulator(rollout_costs=...).")
        missing = sorted(set(dp.tp_degrees) - set(rollout_costs))
        if missing:
            raise ValueError(f"dynamic_parallel uses TP {missing} but rollout_costs has no model for it.")

        table = SlotTable.from_degrees(dp.tp_degrees, dp.n_gpus)
        initial_tp = dp.initial_tp if dp.initial_tp is not None else min(dp.tp_degrees)
        instance_cfg = dict(
            token_budget=cfg.token_budget,
            block_size=cfg.block_size,
            max_running=cfg.max_concurrent,
            max_concurrency=cfg.max_concurrency,
            reject_if_kv_full=cfg.reject_if_kv_full,
            reject_if_waiting=cfg.reject_if_waiting,
            reject_if_running_full=cfg.reject_if_running_full,
            enable_prefix_caching=cfg.enable_prefix_caching,
            eviction=build_eviction(cfg.eviction_strategy),
        )
        fleet = SlotFleet(
            table=table,
            cost_models=rollout_costs,
            kv_blocks_per_tp=dp.kv_blocks_per_tp,
            router=self.router,
            instance_cfg=instance_cfg,
            initial_awake=table.uniform_awake(initial_tp),
            t=0.0,
        )
        planner = build_reshape_planner(dp.planner, **dp.planner_args)
        return fleet, planner

    def _maybe_reshape(self) -> bool:
        """Ask the reshape planner for a new target awake set and apply it if it differs.

        Must only be called at a committed point with no pending speculative events across the
        fleet -- the same precondition `_align_instances` establishes -- since `SlotFleet.reshape`
        reads every awake instance's current resident count. Returns whether a reshape happened.
        """
        from .dynamic_parallel import ReshapeState

        fleet = self._dynamic_fleet
        residents = {inst.instance_id: inst.n_active for inst in fleet.awake_instances}
        state = ReshapeState(
            t=self.t,
            awake=fleet.awake,
            residents=residents,
            queue_depth=self.router.queue_len,
            train_version=self.train_version,
        )
        target = self._reshape_planner.plan(fleet.table, state)
        if target is None or target == fleet.awake:
            return False
        dp = self.cfg.dynamic_parallel
        from_awake = fleet.awake
        aborted = fleet.reshape(target, self.t, reconfig_time_s=dp.reconfig_time_s)
        reprefill_tokens = sum(req.ctx for req in aborted)
        if aborted:
            self.router.enqueue(aborted, self.t)
        self.telemetry.write_reshape(
            self.t, fleet.table, from_awake, target, len(aborted), reprefill_tokens
        )
        return True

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
            inflight=self.inflight,
            ready=self.ready,
            ready_groups=self.ready_groups,
            n_admitted=self.n_admitted,
            n_consumed=self.n_consumed,
            n_instances=self.cfg.n_instances,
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

    def _next_request_shape(self) -> tuple[int, int, int]:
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
        return group_id, prompt, target

    def _next_agentic_request_shape(self) -> tuple[int, int, AgenticTrajectory]:
        """
        Return `(group_id, prompt_len, trajectory)` for the next agentic request.

        Mirrors `_next_request_shape`, capped the same way via `clip_agentic_trajectory`.

        Returns:
            tuple[int, int, AgenticTrajectory]: The group id, the system-capped
                prompt length, and the system-capped turn plan.
        """
        group_id, prompt_len, trajectory = self.agentic_workload.request(self.next_rid)
        prompt, trajectory = clip_agentic_trajectory(
            prompt_len,
            trajectory,
            self.cfg.max_prompt_length,
            self.cfg.max_output_length,
        )
        return group_id, prompt, trajectory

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
        )
        if not placed:
            return 0
        self.telemetry.emit_instance_all(self.instances)
        self.telemetry.emit_gateway(self.t, self.router, self.instances)
        self._emit_inventory()
        return len(placed)

    def _can_place_from_router(self, req: Request) -> bool:
        """Whether placement may atomically admit `req`'s staged group."""
        if req.group_id in self._admitted_group_ids:
            return True
        return self.policy.admit_quota(self._state()) >= self.cfg.group_size

    def _commit_router_placement(self, req: Request, instance_id: int) -> None:
        """Admit `req`'s group if this is its first placement, then report the placement.

        The two halves are not symmetric and the shape says so: admission
        happens once per group, at whichever member lands first, while the
        report happens on every placement. The three loopback paths -- a weight
        update's abort, a preemption overflow reclaim, a returning tool call --
        re-place a group that was admitted long ago, so for them this is a
        placement report and nothing else.
        """
        if req.group_id not in self._admitted_group_ids:
            self._admit_group(req.group_id)
        self.policy.on_route(req, instance_id, self._state())

    def _admit_group(self, group_id: int) -> None:
        """A staged group lands on an instance for the first time.

        Atomic with that first placement rather than with staging: `v_traj` is
        fixed here, so a group the router held through a weight update is
        admitted against the version that actually generates it. Admitting the
        whole group at once, off one member's placement, is what keeps a group
        the indivisible unit of consumption -- its siblings are already queued
        and will follow.
        """
        group = self._staged_groups.pop(group_id)
        for member in group:
            member.v_traj = self.rollout_version
            member.admit_time = self.t
        self.router.rekey(group)
        self._admitted_group_ids.add(group_id)
        self.inflight.extend(group)
        self.n_admitted += len(group)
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
        group: list[Request] = []
        group_id = self.next_group_id
        for index in range(self.cfg.group_size):
            source_group_id, prompt_len, target_len = self._next_request_shape()
            req = self._Request(
                rid=self.next_rid,
                group_id=group_id,
                group_index=index,
                source_group_id=source_group_id,
                prompt_len=prompt_len,
                target_len=target_len,
                v_traj=self.rollout_version,
            )
            self.trajectories[req.rid] = Trajectory(request=req)
            self.next_rid += 1
            group.append(req)

        self.next_group_id += 1
        self._staged_groups[group_id] = group
        self.router.enqueue(group, self.t)
        for req in group:
            self.telemetry.write_request("enqueue", self.t, req)
        return group

    def _stage_one_agentic_group(self) -> list[Request]:
        """Create one prompt group of multi-turn trajectories and expose it to placement.

        `target_len` is set to the *first* turn's length only; the rest of the plan
        lives on the `Trajectory` wrapping each request and is consumed turn by turn
        from `_collect`.
        """
        group: list[Request] = []
        group_id = self.next_group_id
        for index in range(self.cfg.group_size):
            source_group_id, prompt_len, trajectory = self._next_agentic_request_shape()
            req = self._Request(
                rid=self.next_rid,
                group_id=group_id,
                group_index=index,
                source_group_id=source_group_id,
                prompt_len=prompt_len,
                target_len=trajectory.first_gen_len,
                v_traj=self.rollout_version,
            )
            self.trajectories[req.rid] = Trajectory(request=req, pending_turns=list(trajectory.turns))
            self.next_rid += 1
            group.append(req)

        self.next_group_id += 1
        self._staged_groups[group_id] = group
        self.router.enqueue(group, self.t)
        for req in group:
            self.telemetry.write_request("enqueue", self.t, req)
        return group

    def run(self) -> SimResult:
        idle_rounds = 0
        pbar = tqdm(
            total=self.cfg.n_versions,
            desc="simulate versions",
            unit="ver",
            dynamic_ncols=True,
        )
        try:
            while self.train_version < self.cfg.n_versions:
                self._stage()

                # The authoritative take, and the only one: `_run_engine`'s own
                # check is a `consume=False` peek that deliberately does not run
                # the policy's eviction hook. That split is the real framework's
                # shape -- a trainer waits for a sampleable batch, assembles it,
                # re-checks it live, and goes back to waiting if the recheck
                # emptied it -- so the extra rounds here are modelled, not noise.
                batch = self._next_batch(consume=True)
                if batch is not None:
                    self._start_training(batch)
                    idle_rounds = 0
                else:
                    self.policy.on_batch_unavailable(self._state())
                    if not self.inflight and self._stage() == 0 and not self._has_work_pending():
                        idle_rounds += 1
                        if idle_rounds > self.cfg.livelock_rounds:
                            return self._result(livelocked=True)
                        continue

                # One call, both cases. With a step running it advances to that
                # step's deadline and publishes it; with none it advances until
                # a batch is worth taking. The engine reads which from
                # `training_system`, so there is nothing to pass.
                before = (self.t, len(self.inflight), len(self.ready), len(self.dropped))
                self._run_engine()

                if batch is not None:
                    pbar.set_postfix(t=f"{self.t:.1f}s", refresh=False)
                    pbar.update(1)
                    continue

                after = (self.t, len(self.inflight), len(self.ready), len(self.dropped))
                idle_rounds = 0 if after != before else idle_rounds + 1
                if idle_rounds > self.cfg.livelock_rounds:
                    return self._result(livelocked=True)

            return self._result()
        finally:
            pbar.close()

    def _has_work_pending(self) -> bool:
        """Whether anything could still make progress without new staging.

        Read only by `run`'s livelock counter, together with an empty `inflight`
        and a staging pass that credited nothing: all three true means a round
        genuinely cannot advance.
        """
        return any(inst.n_waiting for inst in self.instances) or bool(self.router)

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
        router -- unsafe there, the same precondition `_maybe_reshape` documents -- so eviction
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
                st = self._state()
            return self.policy.take_batch(st)
        return self.policy.peek_batch(st)

    def _collect(self, done: list[Request]) -> None:
        """Retire finished responses, releasing a group once it is whole."""
        complete: list[list[Request]] = []
        for req in done:
            if self._park_for_tool_call(req):
                continue
            if req in self.inflight:
                self.inflight.remove(req)
            # complete_time is already set by _retire via t_local. Do not overwrite.
            self.telemetry.write_request("complete", self.t, req)
            self._observe_completion(req)
            self._ledger.complete(req)
            siblings = self.pending.setdefault(req.group_id, [])
            siblings.append(req)
            if len(siblings) < self.cfg.group_size:
                continue
            complete.append(sorted(self.pending.pop(req.group_id), key=lambda r: r.group_index))
        if not complete:
            return
        # One snapshot after every completion, so each policy call sees this batch.
        st = self._state()
        for group in complete:
            if self.policy.on_group_complete(group, st) is CompleteAction.DROP:
                reason = self._drop_reason_for_complete(group)
                for member in group:
                    member.status = ReqStatus.DROPPED
                    self.dropped.append(member)
                    self.dropped_reasons.append((member, reason))
                    self.telemetry.write_request("drop", self.t, member, drop_reason=reason)
                self._ledger.drop(group[0].group_id)
                self._grant_drop_replacements([group])
            else:
                self.ready_groups.append(group)
                self.ready.extend(group)
        self._emit_inventory()

    def _park_for_tool_call(self, req: Request) -> bool:
        """Pause a just-retired agentic turn for its tool call instead of finishing it.

        Three steps, because three different things own them: the trajectory
        says whether its turn ending is a handoff, it starts the call, and the
        agent proxy takes over waiting for it. A park is a dispatch to that
        component, exactly as placing a request on an instance is a dispatch to
        that instance, which is what lets `_run_engine` seed and invalidate it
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
        reasoning as `_discard`'s `self.trajectories.pop(req.rid, None)`.

        Returns:
            bool: Whether `req` was parked. `_collect` skips its normal
                completion bookkeeping when this is True.
        """
        traj = self.trajectories.get(req.rid)
        if traj is None or not traj.has_next_turn:
            return False
        traj.begin_tool_call(self.t)
        self.agent_proxy.accept(traj)
        return True

    def _resume_from_tool_call(self) -> None:
        """Fold the tool call `AgentProxy` just committed into its trajectory's
        request and send it back to the router.

        No argument: `AgentProxy.commit` already knows which pending call it
        last speculated on -- `_run_engine` only calls this right after
        confirming that component's queued event is the one that fired.
        `prompt_len` stays frozen (see `Trajectory.begin_tool_call`'s
        docstring): the tool tokens and the next turn's budget both go into
        `generated`/`target_len` instead, which is what keeps every block this
        rid has ever cached addressable under the same `("r", rid, j)` key. No
        `cancel()`/`abort_all()` call is needed: `_retire` already freed this
        request's KV with its hashes kept, when the turn ended.
        """
        resumed = self.agent_proxy.commit()
        self.router.enqueue([resumed], self.t)

    def _invalidate_agent_proxy(self, queue: list[QueueEntry]) -> None:
        """Take back `agent_proxy`'s speculation and re-derive it, after
        `_collect` may have parked a trajectory via `_park_for_tool_call`.

        The agent proxy, and only it. Parking never puts anything in front of
        the router, so it cannot invalidate any instance's speculation -- only
        the proxy's own "nearest pending call" answer can have changed, and a
        later-parking, sooner-firing call changes it. No alignment: nothing was
        mutated to produce the old answer and the proxy has no clock, so this
        is a pointer clear and a dict scan, not a fleet-wide undo. That is what
        makes it affordable after every `REQUEST_COMPLETE` whether or not
        anything actually parked.

        The superseded entry is removed rather than left to be noticed later.
        That costs a rebuild of a queue that never exceeds `n_instances + 2`
        entries, and it buys the invariant the loop relies on: an entry in the
        queue is live, so a pop needs no second opinion.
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
        committed = [
            req for req in unique_reqs if req.group_id in self._admitted_group_ids
        ]
        self.policy.on_discard(committed, self._state())
        for group_id in dropped_groups:
            self.pending.pop(group_id, None)
            self._staged_groups.pop(group_id, None)
            self._ledger.drop(group_id)
        self.ready_groups = [
            group for group in self.ready_groups if group[0].group_id not in dropped_groups
        ]

        # Take the dropped requests out of the router queue first. A queued
        # request is inflight but sits on no instance, so the per-instance
        # cancel below would skip it and a later dispatch would place work the
        # simulator has already written off.
        self.router.remove(unique_reqs)
        self.router.release_group_pins(dropped_groups)

        to_cancel: list[Request] = []
        for req in unique_reqs:
            if req in self.inflight:
                self.inflight.remove(req)
                to_cancel.append(req)
            if req in self.ready:
                self.ready.remove(req)
            # A request parked for a tool call is in neither list above (it left
            # its instance when the turn ended), so without this its Trajectory
            # entry would outlive the drop and `_resume_from_tool_call` would
            # later re-enqueue a request the rest of the simulator has written off.
            self.trajectories.pop(req.rid, None)
            # Same reasoning, one layer up: a still-parked trajectory is also
            # registered with the agent proxy, and it has no other way to learn
            # this rid was written off.
            self.agent_proxy.discard(req.rid)
            req.status = ReqStatus.DROPPED
            self.dropped.append(req)
            reason, retry = (group_reasons or {}).get(req.group_id, ("l2_cancel", False))
            self.dropped_reasons.append((req, reason))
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
            for req in (*self.inflight, *self.ready)
            if req.group_id == group_id
        ]
        if not live:
            return
        inflight_group_ids = {req.group_id for req in self.inflight}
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
        pending = [req for gid in wanted for req in self.pending.get(gid, ())]
        staged = [req for gid in wanted for req in self._staged_groups.get(gid, ())]
        live = [
            req for req in (*self.inflight, *self.ready) if req.group_id in wanted
        ]
        return [*reqs, *pending, *staged, *live]

    def _is_cross_instance(self, event: EngineEvent) -> bool:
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

    def _rollback_fleet(self) -> None:
        """Discard every rollout instance's outstanding speculation.

        Every undecided event has an open undo log, so there is nothing here to
        salvage: that became a guarantee when `undoable_events` was deleted, and
        `advance_to`, the one advance that commits without a log, never leaves a
        speculation behind for this to find.
        """
        for comp in self._rollout_components:
            if comp.has_speculation:
                comp.rollback()

    def _align_instances(self, t: float, force_align_t_local: bool = False) -> None:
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
            if force_align_t_local:
                inst.t_local = t

    def _invalidate_fleet(
        self,
        queue: list[QueueEntry],
        t: float,
        force_align_t_local: bool = False,
    ) -> None:
        """Take back every rollout instance's speculation and align their clocks to `t`.

        The fleet, and only the fleet. Something was placed, or is about to be,
        and placement is what makes a rollout instance's answer wrong: it ran
        ahead on a batch that is no longer the batch it will have. Neither
        singleton is touched here -- see `_invalidate_agent_proxy` for the one
        that can also go stale, and `TrainingSystem.has_speculation` for why
        the other never does.

        Alignment belongs to this scope for the same reason the rollback does:
        producing a rollout event moves `t_local`, so after taking the events
        back the fleet is scattered across different instants and the router is
        about to read across it. The agent proxy stores absolute times and has
        no clock to move, which is why its invalidation is a pointer clear.

        Clearing the whole queue rather than filtering is safe because
        `speculate` is idempotent: the reseed that follows re-derives the two
        singletons' entries unchanged.
        """
        self._rollback_fleet()
        queue.clear()
        self._align_instances(t, force_align_t_local=force_align_t_local)

    def _seed_events(self, queue: list[QueueEntry]) -> None:
        """Ask every participant what fires next and put its answer in the queue.

        No bound is passed, so nobody runs on: seeding rebuilds the queue from
        empty, and a bound read off a half-rebuilt queue would let whichever
        instance was asked first race ahead of one not yet asked.

        Idempotent for a participant that was not invalidated -- `speculate`
        returns its outstanding event rather than producing another -- so a
        reseed after `_invalidate_fleet` cleared the queue puts the survivors
        back unchanged.
        """
        assert not queue, "The queue must be empty before seeding."
        for comp in self.components.values():
            event = comp.speculate(self.rollout_version)
            if event is not None:
                heapq.heappush(queue, (event.t, comp.kind, comp.cid))

    def _run_engine(self) -> None:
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
          inside `_collect`): only `agent_proxy` is invalidated
          (`_invalidate_agent_proxy`) -- parking never reaches the router, so no
          instance's speculation can be wrong because of it.
        - An instance completion that makes something dispatchable, or
          `agent_proxy`'s own event firing (a tool call actually returned,
          which does reach the router): every instance is undone and realigned
          (broadcast).
        - `training_system`'s event firing: every instance is invalidated and
          realigned, `agent_proxy`'s pointer is dropped, and the step publishes
          and reports itself (`_finish_training`) before the loop returns.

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
          one that had just started a step.

        Returns when a batch is worth taking, when the training step publishes,
        or when the queue drains. The caller's loop decides what to do next; an
        empty queue is not an error, it means every participant is idle and the
        caller should stage more work.
        """
        queue: list[QueueEntry] = []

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
            t_event, kind, extra = heapq.heappop(queue)

            # --- The training step's deadline fired: publish and report it ---
            if kind is ComponentKind.TRAINING_SYSTEM:
                step = self.training_system.step
                assert step is not None and step.deadline == t_event, (
                    f"the training system's queue entry at t={t_event} does not match its "
                    f"step ({step and step.deadline}). An entry outlived the step it "
                    "was pushed for."
                )
                self._invalidate_fleet(queue, t_event, force_align_t_local=True)
                # Not an invalidation: a finished training step changes nothing
                # about when a tool call returns. This is teardown. The loop is
                # leaving with the proxy holding a speculation nobody will
                # commit or roll back, and `_publish_weights` below can discard
                # a parked trajectory out from under it. Dropping the pointer
                # here means the next `_run_engine` re-derives from whatever
                # survived.
                self.agent_proxy.rollback()
                self.training_system.commit()
                self.telemetry.sync_all(self.instances)
                # The finalize below, inlined for this one exit: it aligned to
                # the deadline rather than to `self.t`, and it has to happen
                # before the publish, which moves the clock by the weight load
                # time and re-pins every instance to it.
                self._align_instances(t_event, force_align_t_local=True)
                self.telemetry.sync_all(self.instances)
                self._finish_training(step)
                return

            # --- Agent proxy entry: a tool call may have fired ---
            if kind is ComponentKind.AGENT_PROXY:
                current = self.agent_proxy.speculate(self.rollout_version)
                assert current is not None and current.t == t_event, (
                    f"the agent proxy's queue entry at t={t_event} does not match its "
                    f"outstanding call ({current and current.t}). "
                    "`_invalidate_agent_proxy` removes the entry it supersedes, so an "
                    "entry reaching here is live."
                )
                # A tool call fired. The fleet is invalidated, not just this
                # component: the resumed request can land on any instance once
                # routed, same as any other dispatchable completion. That is the
                # difference from parking, which never reaches the router.
                self._invalidate_fleet(queue, t_event, force_align_t_local=True)
                self.telemetry.sync_all(self.instances)
                self._resume_from_tool_call()
                if not self._stage():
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
            cross_instance = self._is_cross_instance(event)
            if cross_instance:
                # The event is already committed on `inst` at t_event. The clock
                # has to move before the others are aligned to it, otherwise
                # `_align_instances` would assert against a stale global time.
                self.t = max(self.t, t_event)
                comp.commit()
                self._invalidate_fleet(queue, t_event)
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
                self._invalidate_agent_proxy(queue)

                # Worth stopping for a batch only while no step is running:
                # `TrainingSystem.start` refuses a second one, so a batch taken
                # now could not be trained on anyway.
                if self.training_system.is_idle:
                    if self._next_batch(consume=False) is not None:
                        if not cross_instance:
                            self._invalidate_fleet(queue, t_event)
                        # The batch that is about to be consumed already left every
                        # instance it ran on (it is sitting in `ready`/`pending`), so a
                        # reshape here can only touch unrelated, still-resident requests
                        # on other instances -- safe to decide the next round's shape
                        # right as this one ends, which is exactly when a drained
                        # instance is most likely to exist.
                        if self._dynamic_fleet is not None:
                            self._maybe_reshape()
                        self.telemetry.sync_all(self.instances)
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
                        self._invalidate_fleet(queue, t_event)
                    # A completion already aligned every instance and drained the undo
                    # log here, which is exactly the precondition `_maybe_reshape` needs
                    # (every awake instance's resident count is a committed value, not a
                    # speculative one). Checked before dispatch so a merge this call
                    # produces can receive the very work `_dispatch_router` is about to
                    # place below.
                    if self._dynamic_fleet is not None:
                        self._maybe_reshape()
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
            next_event = comp.speculate(self.rollout_version, queue_top(queue))
            if comp.batched_through is not None:
                self.t = max(self.t, comp.batched_through)
                # Leave out the trailing row, which belongs to the pending event.
                self.telemetry.sync(inst, stats_upto=comp.batched_stats)
            if next_event is not None:
                heapq.heappush(queue, (next_event.t, comp.kind, comp.cid))

        # --- Finalize: settle every instance at the stop time ---
        # Only one case left: the training branch above returns rather than
        # breaking, because it aligns to its own deadline instead.
        self._align_instances(self.t, force_align_t_local=False)
        self.telemetry.sync_all(self.instances)

    def _publish_weights(self) -> None:
        """Publish the finished training step, then pause generation as the policy directs.

        `train_version` advances here, after recompute/train/sync actually finished. The
        policy's publish hook runs first, then rollout loads the new weights, interrupts
        in-flight work if the policy's pause mode is `abort`, rebases unstarted staged
        groups, and opens one new dataset batch -- unless this was the last training
        step, in which case there is nothing left to overlap the new batch with.
        """
        previous_rollout_version = self.rollout_version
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
        if weights_changed and self._staged_groups:
            staged = [req for group in self._staged_groups.values() for req in group]
            for req in staged:
                assert req.generated == 0
                req.v_traj = self.rollout_version
            self.router.rekey(staged)
        if weights_changed and pause_mode == "abort" and self.inflight:
            aborted: list[Request] = []
            for inst in self.instances:
                aborted.extend(inst.abort_all(requeue=False))
            self.router.enqueue(aborted, self.t)
            # What was actually interrupted, which is not `self.inflight`. A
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
            load_t = self.cfg.weight_load_time
            self.t += load_t
            for inst in self.instances:
                inst.t_local = max(inst.t_local, self.t)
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
        consumed_ids = {req.group_id for req in batch}
        self.ready_groups = [
            group for group in self.ready_groups if group[0].group_id not in consumed_ids
        ]
        taken = {id(req) for req in batch}
        self.ready = [req for req in self.ready if id(req) not in taken]
        for group_id in consumed_ids:
            self._ledger.drop(group_id)
        # A consumed group is finished with its instance, so its sticky pin is
        # released. SMG drops the pin when the group's last request retires.
        # Holding it would let a repeating workload be pinned by a group that
        # no longer exists.
        self.router.release_group_pins(consumed_ids)
        for req in batch:
            req.consume_version = self.train_version
            self.consumed.append(req)
            self.n_consumed += 1
            self.telemetry.write_request("consume", self.t, req)
        self._emit_inventory()

    def _start_training(self, batch: list[Request]) -> None:
        """Take `batch` out of inventory, price the step, and start the clock.

        The second half of a training step -- publishing and reporting it --
        belongs to the moment its deadline fires, so it lives in `_run_engine`'s
        training branch rather than here. Everything that half needs is recorded
        on the component as a `TrainingStep`.

        Rollout keeps the previous `rollout_version` until train+sync finish, and
        the policy decides at publish which live groups the new version makes
        worthless.
        """
        started_at = self.t
        dropped_before = len(self.dropped)
        self._consume_batch(batch)

        sequence_lengths = tuple(self._training_sequence_length(req) for req in batch)
        estimate, workload, sync_time, recompute_time = self._train_cycle(sequence_lengths)
        if (
            self.cfg.training_gpu_memory_bytes is not None
            and estimate.peak_memory_bytes > self.cfg.training_gpu_memory_bytes
        ):
            raise RuntimeError(
                f"Predicted training peak memory {estimate.peak_memory_bytes} exceeds configured "
                f"capacity {self.cfg.training_gpu_memory_bytes}."
            )

        # The three durations sum first, then the clock. Float addition is not
        # associative and `self.t` is three orders of magnitude larger than the
        # durations by late in a run, so `self.t + a + b + c` rounds differently
        # from `self.t + (a + b + c)` -- it moved the published deadline in the
        # last two digits, which the byte-identity gate caught and three
        # synthetic event traces did not.
        total_duration = estimate.latency_s + sync_time + recompute_time
        deadline = self.t + total_duration
        self.training_system.start(
            TrainingStep(
                batch=batch,
                deadline=deadline,
                started_at=started_at,
                dropped_before=dropped_before,
                estimate=estimate,
                workload=workload,
                train_time=estimate.latency_s,
                sync_time=sync_time,
                recompute_time=recompute_time,
                total_tokens=sum(sequence_lengths),
            )
        )
        # Mirrors the deadline for `SchedulingRuntime.train_state`, which a
        # strategy forecasting the training pipeline reads. Cleared in
        # `_finish_training`.
        self._training_end = deadline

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
            micro_batch_size=step.workload.micro_batch_size,
            schedule=step.workload.schedule,
            activation_recompute=step.workload.recompute,
            sync_time=step.sync_time,
            recompute_time=step.recompute_time,
            n_inflight=len(self.inflight),
            n_ready=len(self.ready),
            n_pending=sum(len(group) for group in self.pending.values()),
            n_dropped_step=len(self.dropped) - step.dropped_before,
            extrapolation_notes=step.estimate.diagnostics.get("extrapolation_notes"),
        )
        self.policy.check_invariants(self._state())
        self._check_inventory()

    def _check_inventory(self) -> None:
        """Assert the simulator's own bookkeeping contract, once per training step.

        Six containers hold responses and each one means something different.
        Which container a response is in *is* its state, and nothing enforced
        that until this method: a response left in two of them, or missing from
        all of them, changes the consumed and dropped totals a study reports
        and nothing else would notice.

        The four properties, and why each is not obvious:

        1. Exactly one container per response. `_staged_groups` before
           admission, `inflight` while generating, `pending` finished but
           waiting for siblings, then `ready`, then `consumed` or `dropped`.
        2. `ready` and `ready_groups` are two views of one set, flat and
           grouped, so a drop has to leave both.
        3. A trajectory parked for a tool call stays in `inflight` and is
           *also* in `agent_proxy.pending` -- `_collect` returns early on a
           handoff, before the removal. So the proxy's keys are a subset of
           inflight, not a seventh container.
        4. `dropped_reasons` runs parallel to `dropped`, since a reason cannot
           be stored on a C++-backed `Request`. Two lists that must stay in
           step by position.

        Measured before being written down: a probe checking these after every
        inventory mutation saw 228 observations across three synthetic
        configurations and 8,877 across the two calibration runs, with no
        violation. So this encodes an invariant the code already keeps, rather
        than imposing a new one.

        Per training step, not per event: the containers only change shape at
        admission, completion, consumption and discard, and a training step
        boundary is downstream of all four.
        """
        piles = {
            "staged": {r.rid for group in self._staged_groups.values() for r in group},
            "inflight": {r.rid for r in self.inflight},
            "pending": {r.rid for group in self.pending.values() for r in group},
            "ready": {r.rid for r in self.ready},
            "consumed": {r.rid for r in self.consumed},
            "dropped": {r.rid for r in self.dropped},
        }
        names = list(piles)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                overlap = piles[a] & piles[b]
                assert not overlap, (
                    f"response {sorted(overlap)[:4]} is in both `{a}` and `{b}`; "
                    "which container a response is in is its state, so it must be in one"
                )

        grouped = {r.rid for group in self.ready_groups for r in group}
        assert grouped == piles["ready"], (
            f"`ready` and `ready_groups` disagree: flat-only {sorted(piles['ready'] - grouped)[:4]}, "
            f"grouped-only {sorted(grouped - piles['ready'])[:4]}"
        )

        parked = set(self.agent_proxy.pending)
        assert parked <= piles["inflight"], (
            f"parked trajectory {sorted(parked - piles['inflight'])[:4]} is not in `inflight`; "
            "a handoff keeps its inflight slot, it does not move out of it"
        )

        assert len(self.dropped) == len(self.dropped_reasons), (
            f"`dropped` has {len(self.dropped)} entries but `dropped_reasons` has "
            f"{len(self.dropped_reasons)}; they are parallel by position"
        )

    def _result(self, livelocked: bool = False) -> SimResult:
        return SimResult(
            consumed=self.consumed,
            dropped=self.dropped,
            dropped_reasons=self.dropped_reasons,
            sim_time=self.t,
            versions_done=self.train_version,
            livelocked=livelocked,
            train_timestamps=self.train_timestamps,
            train_peak_memory_bytes=self.train_peak_memory_bytes,
            staleness_horizon=self.cfg.staleness_horizon,
        )

