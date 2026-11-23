"""Simulation configuration and result dataclasses."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..component.rollout.engine import Request
from ..telemetry.levels import check_level
from ..workload.agentic import AgenticTrajectory, AgenticWorkload, ToolTurn
from ..workload.grouped import GroupedWorkload
from .report import StalenessReport, summarize

if TYPE_CHECKING:
    from .dynamic_parallel import DynamicParallelConfig


def clip_length(length: int, max_length: int | None) -> int:
    """Truncate `length` to `max_length` when a system cap is set."""
    if max_length is None:
        return length
    if max_length < 1:
        raise ValueError(f"Expected max_length >= 1, got {max_length!r}.")
    return min(length, max_length)


def clip_total_length(
    prompt_len: int,
    output_len: int,
    max_prompt_length: int | None,
    max_output_length: int | None,
) -> tuple[int, int]:
    """Cap a `(prompt, output)` pair the way the serving stack really caps it.

    The prompt is capped on its own, because truncation happens before the
    request is ever dispatched. The output is then capped on the **total**:

        output <= (max_prompt_length + max_output_length) - prompt_len

    which is what PSRL computes (`vllm_async_server.py`, the `max_tokens`
    fallback `min(response_length, response_length + prompt_length - len(prompt_ids))`).
    A short prompt therefore buys extra output budget, and the measured run
    shows it: 242 of 398 never-interrupted requests generated more than the
    10240 response cap, every one of them landing exactly on
    `11264 - prompt_len` (e.g. prompt 90 -> 11174 tokens).

    Capping the two dimensions independently understates a short-prompt
    request by up to `max_prompt_length` tokens of generation. On the DAPO
    trace, whose prompts are 90-200 tokens against a 1024 cap, that is ~900
    tokens per request, which made the simulated first batch finish at 342.6 s
    against a measured 386.6 s.

    Args:
        prompt_len: Sampled prompt length.
        output_len: Sampled output length.
        max_prompt_length: Prompt cap. None means uncapped.
        max_output_length: Output cap, and with the prompt cap it sets the
            total budget. None means uncapped.

    Returns:
        The capped `(prompt_len, output_len)` pair.

    TODO(lhy): Enrich what the trace records and make the sampling assumption
    selectable. A trace currently stores one `(prompt_len, output_lens)` tuple
    per group, which is the total-length distribution and nothing more. An
    agentic or interrupted trajectory is really a *sequence* of segments, so
    worth recording: per-segment lengths, the summed response length, and the
    turn count. Then expose switches at simulate time for which distribution to
    draw from: total length (today's behaviour), per-segment, or summed
    response, so the effect of each assumption can be measured instead of
    being baked in here.
    """
    prompt = clip_length(prompt_len, max_prompt_length)
    if max_output_length is None:
        return prompt, output_len
    if max_prompt_length is None:
        return prompt, clip_length(output_len, max_output_length)
    # The budget is the full context the stack is willing to hold, so a prompt
    # shorter than its cap leaves the remainder available for generation.
    budget = max_prompt_length + max_output_length - prompt
    # At least one token, so a prompt pinned at its cap still generates.
    return prompt, max(1, min(output_len, budget))


def clip_agentic_trajectory(
    prompt_len: int,
    trajectory: AgenticTrajectory,
    max_prompt_length: int | None,
    max_output_length: int | None,
    max_model_len: int = 0,
) -> tuple[int, AgenticTrajectory]:
    """
    Cap a multi-turn trajectory the way `clip_total_length` caps a single turn.

    Each turn is its own generate call in the real system, so the engine's
    context limit applies turn by turn against a context that also grows by the
    tool tokens injected between turns. A turn whose available budget falls under
    one token ends the trajectory there, dropping later turns, rather than
    generating a degenerate zero-length turn.

    Args:
        prompt_len: Sampled prompt length.
        trajectory: The unclipped multi-turn plan.
        max_prompt_length: Prompt cap. None means uncapped.
        max_output_length: Per-turn output cap. None means uncapped and returns
            the trajectory unchanged.
        max_model_len: Longest context the engine holds. Zero derives it as
            `max_prompt_length + max_output_length`, the budget this function
            assumed before the two were told apart.

    Returns:
        tuple[int, AgenticTrajectory]: The capped prompt length and the
        possibly-truncated trajectory.
    """
    prompt = clip_length(prompt_len, max_prompt_length)
    if max_output_length is None:
        return prompt, trajectory

    if max_model_len > 0:
        context_cap = max_model_len
    else:
        context_cap = None if max_prompt_length is None else max_prompt_length + max_output_length

    def budget(context_len: int) -> int:
        room = max_output_length
        if context_cap is not None:
            room = min(room, context_cap - context_len)
        return room

    context_len = prompt
    first_gen_len = max(1, min(trajectory.first_gen_len, budget(context_len)))
    context_len += first_gen_len
    kept_turns: list[ToolTurn] = []
    for turn in trajectory.turns:
        context_len += turn.tool_tokens
        if budget(context_len) < 1:
            break
        next_gen_len = max(1, min(turn.next_gen_len, budget(context_len)))
        kept_turns.append(
            ToolTurn(
                tool_tokens=turn.tool_tokens,
                tool_latency=turn.tool_latency,
                next_gen_len=next_gen_len,
            )
        )
        context_len += next_gen_len
    return prompt, AgenticTrajectory(first_gen_len=first_gen_len, turns=tuple(kept_turns))


@dataclass
class SimConfig:
    """Configuration for a single simulation run."""

    batch_size: int = 8
    """Prompt groups consumed per training step.

    Responses per step is `batch_size * group_size`. GRPO scores a response against
    its own group, so a group is the indivisible unit of a training batch.
    """
    group_size: int = 1
    """Responses sampled per prompt, the recipe's `rollout_n`.

    Must equal `workload.group_size`. Only a trace carries real groups. The
    synthetic distributions produce one response per prompt.
    """
    staleness_horizon: int | None = None
    """Version bound the policy declares, or None for a system without one.

    A read-only copy: the policy owns the ground truth. Set by the CLI from
    `policy.horizon`.
    """
    ingress_window_groups: int = 0
    """Groups admitted before the dataset stops feeding the router.

    0 derives `(staleness_horizon + 1) * batch_size`, or `2 * batch_size` when
    the policy declares no horizon.
    """
    ingress_lifetime_cap: bool = False
    """Whether the regular per-publish ingress top-up stops once
    `n_versions * batch_size` groups have ever been granted. See
    `JobConfig.ingress_lifetime_cap` (`srl/config/schema.py`) for why this
    defaults off.
    """
    n_versions: int = 20
    sync_time: float = 0.0
    training_tp: int = 1
    training_pp: int = 1
    training_dp: int = 1
    training_cp: int = 1
    training_pipeline_layout: tuple[int, ...] | None = None
    """Explicit per-stage transformer-layer counts for training. See
    `TrainingParallelism.pipeline_layout`. None (the default) means every stage
    holds `num_layers / training_pp` layers.
    """
    training_micro_batch_size: int = 1
    training_max_tokens_per_microbatch: int | None = None
    """Token budget per training microbatch. None groups by `training_micro_batch_size`.

    Pass the already-multiplied budget: verl computes
    `max_token_len = ppo_max_token_len_per_gpu * sp_size`, and `sp_size` equals TP
    under Megatron sequence parallelism. See `TrainingWorkload`.
    """
    training_schedule: str = "1f1b"
    activation_recompute: str = "none"
    training_optimizer: str = "adam"
    training_gpu_memory_bytes: int | None = None
    token_budget: int = 8192
    kv_blocks: int = 100_000
    block_size: int = 16
    enable_prefix_caching: bool = True
    max_concurrent: int | None = None
    max_concurrency: int | None = None
    reject_if_kv_full: bool = False
    reject_if_waiting: bool = False
    reject_if_running_full: bool = False
    eviction_strategy: str = "vllm_lru"
    """Which resident pays when the KV pool cannot fund a decode step.

    vllm_lru | longest_ctx. Independent of the routing strategy on
    purpose: the two decisions are made by different components, and separating
    them is what lets an experiment move one and hold the other fixed.
    """
    routing_strategy: str = "request_num_balance"
    """Which instance a queued request is sent to.

    The default reproduces the former least-active selection exactly, so it is
    the behaviour-preserving choice as well as the one the matched PSRL run
    uses. See `component/rollout/router/strategies/`.
    """
    routing_strategy_args: dict = field(default_factory=dict)
    """Per-strategy keyword arguments, e.g. `cache_threshold` for prefix_aware."""
    router_sort_key: str = "small_id"
    """Tie-break among same-version requests: small_id, short_length, long_length.

    Arrival order by default: a length key makes placement depend on how much
    of the dataset is staged, which couples the result to an unrelated flow
    limit.
    """
    router_queue_window: int = 32
    """Queued requests a ranking strategy chooses among per placement."""
    max_concurrent_seqs_per_instance: int = 0
    """Router-side cap on requests one instance may hold. 0 disables it."""
    max_active_trajectories: int = 0
    """Cap on responses admitted and still unfinished, parked turns included.

    Zero disables the limb. This models a deployment's docker container pool,
    not the router's per-instance request cap: a trajectory keeps its slot
    while parked on a tool call, and a staged group that has not been admitted
    holds none. Admission is atomic per prompt group, so the cap must be at
    least `group_size`.
    """
    session_scheduler: str = "passthrough"
    """Which sessions the agent proxy hangs and continues between turns.

    passthrough | thunder_agent | thunder_agent_original | shadow_length_agent.
    The default hangs nothing, so the agent proxy behaves exactly as it did
    before this knob existed. `thunder_agent_original` and
    `shadow_length_agent` also decide first placement and must be paired with
    `router.strategy: session_pinned`. See
    `component/agent/session/`.
    """
    session_scheduler_args: dict = field(default_factory=dict)
    """Per-scheduler keyword arguments, e.g. `buffer_per_session` for `thunder_agent`."""
    router_reject_on_waiting: bool = False
    """Whether the router skips an instance that already has its own queue."""
    router_reject_preempted_on_waiting: bool = False
    """Whether preemption loopbacks skip instances with a local queue."""
    enable_group_sticky: bool = False
    """Pin a prompt group's responses to the instance that took the first one."""
    enable_trajectory_sticky: bool = False
    """Pin a resumed request (abort or preemption loopback) back to its prior instance.

    Off by default so placement stays the strategy's decision; see
    `RouterConfig.enable_trajectory_sticky` for why.
    """
    weight_load_time: float = 0.0
    """Rollout-side weight-load latency after a training step publishes.

    The real system pauses rollout while vLLM executes `pull_model` and
    `reset_prefix_cache`. Measured at 4-5 s on the matched PSRL run
    (the gap between train-end and the first nonzero `num_running_reqs`).
    This is separate from `sync_time`, which covers the NIXL transfer
    to the training nodes.
    """
    colocate: bool = False
    """Whether rollout and training take turns on one set of GPUs.

    Taking a batch interrupts every instance: each resident goes back to the router with its
    tokens and without its KV, and nothing is placed until the step publishes. False runs the
    two on separate GPUs, where rollout keeps generating through a training step.
    """
    rollout_to_train_time: float = 0.0
    """Seconds to hand the GPUs from rollout to training. Charged at the start of every colocated step."""
    train_to_rollout_time: float = 0.0
    """Seconds to hand them back. Charged at the end of every colocated step, before the publish."""
    max_waiting_after_preempt: int | None = None
    """Instance queue depth past which preempted requests return to the router.

    vLLM's `preemption_notification_threshold`: a preempted request is requeued
    locally first, and only handed back once the local queue is congested,
    because requeueing into a congested instance makes it worse. None disables
    the path, leaving every preemption local.
    """
    workload: GroupedWorkload = field(
        default_factory=lambda: GroupedWorkload.from_lengths([512], [100])
    )
    agentic_workload: AgenticWorkload | None = None
    """Multi-turn workload source, used instead of `workload` when set.

    A trajectory from this source pauses for a simulated tool call between
    turns rather than generating its whole response in one pass. See
    `srl/workload/agentic/source.py`.
    """
    max_prompt_length: int | None = None
    max_output_length: int | None = None
    max_model_len: int = 0
    """Longest context one request may hold, in tokens.

    Zero derives it as `max_prompt_length + max_output_length`, the contract
    `clip_total_length` and `clip_agentic_trajectory` shipped with. A deployment
    can set the three independently -- SWE-agent-LM-7B caps the initial prompt at
    4096 and each generation at 16384 while the engine accepts 32768 tokens --
    so an agentic run states it. See `JobConfig.max_model_len`.
    """
    n_instances: int = 1
    dynamic_parallel: DynamicParallelConfig | None = None
    """A fleet of slots at possibly-mixed TP degrees, reshaped mid-round by a planner, in place
    of the plain `n_instances`-uniform-TP1-instances fleet. None keeps the static path exactly as
    it has always behaved; `n_instances` is ignored when this is set, since instance count is
    then `len(SlotTable.from_degrees(tp_degrees, n_gpus).slots)`, not a scalar. Requires
    `backend="native"` and a `rollout_costs` map on `Simulator.__init__` covering every degree in
    `tp_degrees`."""
    livelock_rounds: int = 50
    telemetry_level: str = "standard"
    """Which streams the run writes: `off`, `standard` or `full` (see `srl.telemetry.levels`).

    It is a simulation parameter, not only an output switch: when no per-event occupancy stream is
    written, each rollout instance batches its iterations (`SimTelemetry.instance_stream_suppressed`).
    """

    def __post_init__(self) -> None:
        check_level(self.telemetry_level)
        if self.batch_size < 1:
            raise ValueError(f"batch_size counts prompt groups and must be >= 1, got {self.batch_size}.")
        if self.group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {self.group_size}.")
        # Agreement is required rather than derived, so a directly constructed
        # SimConfig cannot silently disagree with its own workload.
        active_group_size = (
            self.agentic_workload.group_size
            if self.agentic_workload is not None
            else self.workload.group_size
        )
        if self.group_size != active_group_size:
            raise ValueError(
                f"group_size {self.group_size} does not match the workload's "
                f"{active_group_size}."
            )
        handovers = (self.rollout_to_train_time, self.train_to_rollout_time)
        if not self.colocate:
            if any(handovers):
                raise ValueError(
                    f"rollout_to_train_time and train_to_rollout_time only apply under colocate, "
                    f"got {handovers!r}."
                )
            return
        if self.dynamic_parallel is not None:
            raise ValueError("Colocate cannot run with dynamic_parallel. Training takes every GPU, not a slot subset.")
        if self.weight_load_time > 0:
            raise ValueError(
                f"weight_load_time={self.weight_load_time!r} would be charged twice under colocate, "
                "where train_to_rollout_time already covers loading the new weights. Set it to 0."
            )
        if min(handovers) < 0:
            raise ValueError(f"Handover times must be non-negative, got {handovers!r}.")

    @property
    def responses_per_step(self) -> int:
        """Responses in one training batch."""
        return self.batch_size * self.group_size


@dataclass(frozen=True)
class EngineTimeStats:
    """One instance's engine time, aggregated across the fleet as mean +/- sd.

    Every field is a per-instance quantity: how much engine time that instance
    spent, what share of its own time was prefill, and what a prefill-bearing
    step cost it. Reporting them per instance is what makes a fleet-wide change
    legible, since the totals sum over instances that ran in parallel and are
    therefore much larger than the span.
    """

    instances: int
    """How many instances the mean is over. The standard deviation is the sample
    one, and is 0.0 when there is only one instance to average."""

    prefill_s: float
    prefill_s_std: float
    decode_s: float
    decode_s_std: float
    prefill_share: float
    """Mean over instances of `prefill_s / (prefill_s + decode_s)`."""
    prefill_share_std: float
    prefill_step_ms: float
    """Mean duration of a step that carried any prefill."""
    prefill_step_ms_std: float
    prefill_in_step: float
    """Mean share of such a step that the prefill accounted for."""
    prefill_in_step_std: float
    hit_rate: float
    """Prefix-cache hits over the prefill work that instance was asked for."""
    hit_rate_std: float
    computed_tokens: int
    """Total prefill tokens the fleet actually computed, i.e. cache misses."""
    prefill_steps: float
    prefill_steps_std: float


@dataclass(frozen=True)
class RouteDecisionStats:
    """Aggregated over every decision trace a routing strategy produced this
    run, via `pop_decision_trace`.

    Meaningful only for a strategy built with its own trace flag on (e.g.
    `CacheAwareV1(record_decision_trace=True)`); every other strategy and
    every default-configured one produces none, so `SimResult.route_decisions`
    stays None and this dataclass is never built.
    """

    decisions: int
    """Every successfully placed decision a strategy's trace covered. Does
    not include refused attempts. See `refused`, counted separately so a
    chronically-refused request's retries cannot dilute or inflate these
    numbers."""
    imbalanced: int
    """Decisions routed by the imbalance override, which never looked at
    cache affinity at all."""
    imbalanced_tokens_lost: float
    """Sum, over imbalanced decisions, of `best_hit_tokens - chosen_matched_tokens`."""
    scored: int
    """Decisions placed on the candidate cache scoring itself picked."""
    scored_gated_fallback: int
    """Decisions where scoring found a candidate, but every scored candidate
    was rejected by the admission gate, falling back to least-loaded."""
    scored_gated_fallback_tokens_lost: float
    no_score_fallback: int
    """Decisions where no candidate matched any prefix at all."""
    refused: int
    """Refusal attempts: `select` returned None because every candidate was
    gated out. Counted per dispatch retry, not deduplicated per request.
    A request refused on five consecutive dispatch passes contributes 5,
    so this is retry pressure, not a request count. Kept out of `decisions`,
    every branch counter above, and both `tokens_lost` sums. Those describe
    placement outcomes, and folding a retry-weighted count into them would
    let one stuck request dominate a percentage meant to describe something
    else entirely."""


@dataclass
class SimResult:
    """Simulation output."""

    consumed: list[Request] = field(default_factory=list)
    dropped: list[Request] = field(default_factory=list)
    dropped_reasons: list[tuple[Request, str]] = field(default_factory=list)
    """Parallel to `dropped`. The reason lives here since a C++-backed request
    does not support new attributes, not on `Request` itself."""
    sim_time: float = 0.0
    versions_done: int = 0
    livelocked: bool = False
    train_timestamps: list[tuple[float, float]] = field(default_factory=list)
    train_peak_memory_bytes: list[int] = field(default_factory=list)
    staleness_horizon: int | None = None
    """The policy's declared horizon, copied from `SimConfig` for `staleness_report`."""
    session_hangs: int = 0
    """Times the session scheduler hung a session over the whole run.

    Zero under `passthrough`, and zero under any scheduler whose trigger never
    fired -- which is the check that a scheduler arm actually exercised its
    mechanism rather than running the baseline under a different name.
    """
    session_continues: int = 0
    """Times a scheduler readmitted a hung session."""
    route_decisions: RouteDecisionStats | None = None
    """Aggregated routing-strategy decision trace for the run, or None when
    no decision, placed or refused, was ever traced. See `RouteDecisionStats`.
    """
    engine_time: EngineTimeStats | None = None
    """Where the fleet's engine time went, as a per-instance mean +/- sd.

    None when the run took no engine steps.
    """

    def staleness_report(self) -> StalenessReport:
        """Token-weighted staleness distribution plus wasted tokens from drops."""
        return summarize(self.consumed, self.dropped_reasons, self.staleness_horizon)

    @property
    def n_consumed(self) -> int:
        return len(self.consumed)

    @property
    def staleness_true_values(self) -> list[int]:
        return [r.staleness_true() for r in self.consumed]

    @property
    def staleness_reported_values(self) -> list[int]:
        return [r.staleness_reported() for r in self.consumed]

    @property
    def max_staleness_true(self) -> int:
        vals = self.staleness_true_values
        return max(vals) if vals else 0

    @property
    def max_staleness_reported(self) -> int:
        vals = self.staleness_reported_values
        return max(vals) if vals else 0

    @property
    def throughput(self) -> float:
        """Tokens per simulated second, summed over `r.generated`.

        For an agentic trajectory, `generated` also carries simulated
        tool-injected tokens (see `Simulator._resume_from_tool_call`), so this
        is not model-decode throughput alone on that workload.
        """
        if self.sim_time <= 0:
            return 0.0
        total_tokens = sum(r.generated for r in self.consumed)
        return total_tokens / self.sim_time

    def scg(self, s: int) -> float:
        """Tokens from trajectories consumed with staleness_true <= s, per second.

        Tokens rather than a trajectory count, since SCG is goodput and
        trajectories can vary enormously in length, so a count would weight a
        short response the same as a long one. Tokens are also directly
        comparable with `throughput`, the same quantity without the staleness
        filter. Includes tool-injected tokens on an agentic workload; see
        `throughput`.

        Uses staleness_true (v_min of segments), not staleness_reported (v_max).
        The two differ on any trajectory interrupted by a weight update, and using
        v_max would understate staleness on exactly those partial-rollout cases.

        Args:
            s: Staleness bound. A trajectory counts when every token it carries
                was generated within `s` weight versions of its consumption.

        Returns:
            Tokens per simulated second. `scg(max_staleness_true)` equals
            `throughput` by construction, since no trajectory is then excluded.
        """
        if self.sim_time <= 0.0:
            return 0.0
        tokens = sum(r.generated for r in self.consumed if r.staleness_true() <= s)
        return tokens / self.sim_time

    def scg_count(self, s: int) -> float:
        """Trajectories consumed with staleness_true <= s, per simulated second.

        The count-based form of `scg`, the right unit when comparing fleets on a
        workload whose lengths are uniform.
        """
        if self.sim_time <= 0.0:
            return 0.0
        count = sum(1 for r in self.consumed if r.staleness_true() <= s)
        return count / self.sim_time

    def scg_curve(self, s_values: Sequence[int] | None = None) -> dict[int, float]:
        """SCG(S) in tokens/second for each S in s_values.

        Defaults to 0..max_staleness_true inclusive, which covers the full curve
        without requiring the caller to know the range in advance.
        """
        if s_values is None:
            max_s = self.max_staleness_true
            s_values = range(max_s + 1)
        return {s: self.scg(s) for s in s_values}

    def scg_w(self, w: Callable[[int], float]) -> float:
        """SCG_w = sum_k w(staleness_true(k)) / sim_time (§4.4 of the design spec).

        w(s) = 1[s <= S] recovers the hard-constraint SCG(S).
        """
        if self.sim_time <= 0.0:
            return 0.0
        return sum(w(r.staleness_true()) for r in self.consumed) / self.sim_time
