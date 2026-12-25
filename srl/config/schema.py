"""Hydra structured configs for SimRL."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .policies import PsrlPolicyConfig


@dataclass
class ParallelismConfig:
    """Parallel degrees. Megatron expert groups overlap with the training mesh."""

    tp: int = 1
    pp: int = 1
    dp: int = 1
    cp: int = 1
    # Explicit per-stage transformer-layer counts, stage 0 first. Null (the default)
    # means every stage holds num_layers / pp layers. Set this when the layers do
    # not divide evenly across pp stages, or to rebalance stage load against the
    # embedding/output-projection weight only stage 0 and the last stage carry --
    # Megatron's own --pipeline-model-parallel-layout does the same thing on the
    # training side. Length must equal pp. See TrainingParallelism.pipeline_layout.
    pipeline_layout: list | None = None
    ep: int = 1


@dataclass
class RolloutCostConfig:
    """Rollout inference cost model configuration."""

    name: str = "roofline"
    F: float = 0.005
    W: float = 0.001
    G: float = 0.0001
    A_p: float = 0.0
    A_d: float = 1e-7
    b: int = 16
    artifact_path: str = ""
    parallelism: ParallelismConfig = field(default_factory=ParallelismConfig)
    h: int = 4096
    m: int = 11008
    C1: float = 0.0
    C2: float = 0.0
    C3: float = 0.0
    C4: float = 0.0
    C5: float = 0.0
    # ComposedRollout: predict from measured kernel tables instead of fitted coefficients.
    kernel_table_root: str = ""
    gpu: str = ""
    model_path: str = ""
    attention_backend: str = ""
    utility_surface: str = "pchip"
    decode_integration_stride: int = 1024
    # Per-request KV depth above which a decode segment uses the O(1) closed form instead of
    # the lattice integrator. Defaults to effectively disabled: measured end to end on the
    # DAPO trace the fast path gave 1.2x for 4.6% deviation, which is not a good trade.
    saturation_step_threshold: int = 1 << 62
    prefill_attention: str = "chunk_work"
    """mean_extent | chunk_work.

    Selects the feature the quadratic prefill term is priced against. `mean_extent`
    uses the sum of squared extents, the feature the fitted artifacts were
    regressed on. `chunk_work` uses twice the causal chunk work, which equals that
    sum when nothing is cached and drops the cached prefix otherwise.
    """
    decode_comm_backend: str = ""
    """Collective table a decode step reads. Empty keeps the eager `vllm` table.

    Named per phase rather than globally because the one-shot table is valid only below
    FlashInfer's strategy boundary, and a prefill message is above it.
    """


@dataclass
class DistributionConfig:
    """Length distribution configuration for one dimension (prompt or output).

    `lo` / `hi` describe the distribution's own support where that family needs
    them (for example uniform or powerlaw). Per-request caps belong on `JobConfig`.
    """

    name: str = "uniform"
    n: int = 200
    seed: int = 42
    lo: int = 50
    hi: int = 200
    short_len: int = 50
    long_len: int = 500
    long_frac: float = 0.25
    mu: float = 4.0
    sigma: float = 1.0
    alpha: float = 2.0


@dataclass
class JointTraceConfig:
    """Joint group trace source (see `srl-workload collect-groups`).

    Also used, as a small real seed trace, by `workload.source=fit` (see `FitConfig`) and by
    `workload.source=agentic`.
    """

    path: str = ""
    n_groups: int = 0


@dataclass
class FitConfig:
    """Statistical-fit workload source: sample a larger synthetic trace from a small real one.

    Fits independently on two axes (`prompt_mode`, `group_mode`), each "exact" (bootstrap real
    data) or "fit" (sample from a fitted continuous family). See `srl/workload/fit.py`.
    """

    # "exact" bootstraps whole real (prompt_len, group) rows together; "fit" samples fresh
    # prompt lengths from a fitted continuous family, still correlated to each group's own
    # center via a fitted regression, so sampled prompts can extrapolate beyond what the
    # seed trace happened to cover.
    prompt_mode: str = "exact"

    # "exact" reuses a real group's own residual shape (or, when prompt_mode="fit", a
    # uniformly random real group's shape); "fit" draws from a pooled residual distribution
    # fit across every real group's non-capped responses, plus a point mass at the cap.
    group_mode: str = "exact"

    # Synthetic groups to sample. 0 reads the (possibly trace.n_groups-capped) seed trace's
    # own group count. Distinct from trace.n_groups, which caps how many real groups are
    # read FROM the seed trace in the first place.
    n_groups: int = 0

    # RNG seed for sampling.
    seed: int = 42


@dataclass
class AgenticFitConfig:
    """Statistical-fit agentic workload source: sample a larger synthetic AgenticWorkload trace
    from a small real one. See `srl/workload/agentic/fit.py`.

    Five independent axes, each "exact" (bootstrap/resample real data) or "fit" (sample from a
    fitted continuous family), any combination.
    """

    # "exact" bootstraps whole real (prompt_len, group) rows together; "fit" samples fresh
    # prompt lengths from a fitted continuous family.
    prompt_mode: str = "exact"

    # "exact" copies a donor trajectory's own turn count; "fit" draws from a distribution fit
    # across every real trajectory's turn count, correlated to log(prompt_len).
    turn_count_mode: str = "exact"

    # "exact" resamples from a donor's own first_gen_len plus every turn's next_gen_len (one
    # pooled axis -- first_gen_len is "turn 0"'s generation length); "fit" draws from a
    # distribution fit across every real trajectory's pooled generation lengths.
    next_gen_len_mode: str = "exact"

    # "exact" resamples from a donor's own per-turn tool_tokens (empty for a zero-turn donor,
    # which falls back to every real trajectory's pooled values); "fit" draws from a
    # distribution fit across every real trajectory with at least one turn.
    tool_tokens_mode: str = "exact"

    # Same as tool_tokens_mode, for the tool_latency axis.
    tool_latency_mode: str = "exact"

    # Synthetic groups to sample. 0 reads the (possibly trace.n_groups-capped) seed trace's
    # own group count.
    n_groups: int = 0

    # RNG seed for sampling.
    seed: int = 42


@dataclass
class WorkloadConfig:
    """Workload source: synthetic distributions, a joint group trace, a fit sampled from one,
    an agentic trace, or a fit sampled from one."""

    source: str = "distributions"
    output: DistributionConfig = field(default_factory=DistributionConfig)
    prompt: DistributionConfig = field(
        default_factory=lambda: DistributionConfig(name="fixed", lo=512, hi=512)
    )
    trace: JointTraceConfig = field(default_factory=JointTraceConfig)
    fit: FitConfig = field(default_factory=FitConfig)
    agentic_fit: AgenticFitConfig = field(default_factory=AgenticFitConfig)


@dataclass
class TrainingCostConfig:
    """Training latency, memory, and runtime parallelism configuration."""

    name: str = "fixed"
    artifact_path: str = ""
    track_visits: bool = False
    # Composed FSDP: predict from measured kernel tables instead of a fitted artifact.
    kernel_table_root: str = ""
    gpu: str = ""
    model_path: str = ""
    utility_surface: str = "pchip"
    # Price a weight-gradient GEMM whose token count was not swept by interpolating between
    # the nearest measured slices. 6.0% MRE on the Qwen3.5 table; opt-in.
    interpolate_gemm_token_axis: bool = False
    # JSON with this host's GDN stall and offload coefficients. Empty keeps the in-code
    # defaults, which describe the host they were measured on.
    host_calibration_path: str = ""
    # JSON with one model's measured rate for kernels no op family names (staging copies,
    # fp32 gradient accumulation, compiled regions). Empty keeps the in-code table proxy.
    framework_calibration_path: str = ""
    latency_s: float = 1.0
    peak_memory_bytes: int = 0
    parallelism: ParallelismConfig = field(default_factory=ParallelismConfig)
    micro_batch_size: int = 1
    schedule: str = "1f1b"
    activation_recompute: str = "none"
    optimizer: str = "adam"
    parameter_dtype: str = "bf16"
    gradient_dtype: str = "fp32"
    optimizer_state_dtype: str = "fp32"
    distributed_optimizer: bool = True
    # Feature names for which out-of-domain queries are allowed. Empty means strict.
    # Valid names: FSDP latency: num_microbatches, sequences_per_microbatch, tokens
    #              FSDP memory:  num_microbatches, activation_tokens
    #              Megatron latency: micro_batch_size, pipeline_slots, tokens
    #              Megatron memory:  activation_bytes, profiled_dp
    extrapolate: list = field(default_factory=list)
    # Permit a Hydraulis memory query at a pp this artifact never measured, by
    # borrowing the calibration from a pp it does hold at the same tp. See
    # HydraulisTrainingCost.from_artifact's own docstring for why this is memory-only
    # (latency already crosses any pp unconditionally) and why it is an opt-in.
    allow_pp_extrapolation: bool = False
    # Permit a Hydraulis query at cp > 1 against an artifact fitted at cp == 1.
    # The prediction is an analytical projection, not a measured cell; required
    # for deployments whose training mesh uses context parallelism.
    allow_context_parallel: bool = False
    gpu_memory_mib: int | None = None
    model_params: int = 0
    peak_flops: float = 312e12
    memory_bandwidth: float = 2e12
    overhead_factor: float = 1.1
    bytes_per_parameter: float = 16.0
    time_per_token: float = 1e-4
    base_memory_bytes: int = 0
    # How real trajectory lengths become microbatches. Profiling measures uniform
    # shapes, so this is a simulate-time choice, and the three modes span a measured
    # 1.17x to 4.34x latency range on DAPO-like bimodal lengths.
    batching_mode: str = "pad_to_max"
    # Token budget per rank for the token_budget mode. verl's default is 10240.
    max_tokens_per_rank: int | None = None
    # Which profiled FSDP mesh to answer for. A cell is a measurement of one mesh, so an
    # artifact spanning several shard degrees cannot infer the choice. Null lets a
    # single-mesh artifact infer it. parallelism.dp must equal shard * replicate.
    shard_size: int | None = None
    replicate_size: int | None = None
    # Discrete FSDP cell selectors. Must match a profiled cell.
    optimizer_offload: bool = False
    reshard_after_forward: bool = True
    # Ulysses sequence-parallel degree of the profiled cell. 1 means plain FSDP.
    sequence_parallel: int = 1
    # Qwen3.5 GDN kernel backend the cell was measured with: fla | eager. Meaningful
    # only for hybrid models; "eager" is transformers' pure-torch fallback.
    gdn_impl: str = "fla"
    # Batch layout the cell was measured with: bshd (padded per row) | thd (one
    # packed row; the trainer's use_remove_padding=True path). thd is the default
    # because it is what verl's FSDP path runs; a bshd artifact must be asked for
    # explicitly.
    packing: str = "thd"


@dataclass
class SyncCostConfig:
    """Weight sync cost configuration."""

    name: str = "fixed"
    sync_time: float = 0.0


@dataclass
class RecomputeCostConfig:
    """Recompute cost configuration."""

    # fixed | analytical | training_forward | training_forward_fitted.
    # training_forward prices the log-prob pass as a FLOP-derived fraction of the
    # fitted training step (2/8 under full recomputation). training_forward_fitted
    # reads the `forward` component measured in the FSDP profile; prefer it when the
    # artifact has one, because the FLOP fraction fails when the backward is
    # disproportionately expensive.
    name: str = "fixed"
    time_per_token: float = 0.0
    model_params: int = 0
    peak_flops: float = 312e12
    overhead_factor: float = 1.1

    # training_forward's unembedding correction needs hidden_size, vocab_size and
    # parameter_count. They are NOT configured here: they describe the model whose
    # fitted training curve this scales, so they are read from the training
    # artifact (or the run's checkpoint when the training model has no fit behind
    # it). Configuring them separately let the correction describe one
    # architecture while the curve it multiplied described another.


@dataclass
class JobConfig:
    """Basic job settings for one simulation run."""

    n_versions: int = 20
    batch_size: int = 8
    """Prompt groups consumed per training step, not responses."""
    group_size: int | None = None
    """Responses per prompt. None reads it from the workload."""
    # Per-request caps applied after sampling. None means no truncation.
    max_prompt_length: int | None = None
    max_output_length: int | None = None
    max_model_len: int = 0
    """Longest context the engine will hold for one request, in tokens.

    A deployment fact, not a derived sum: a run can cap the initial prompt at
    4096 and each generation at 16384 while the engine still accepts a 32768-token
    context once tool output has accumulated. Zero derives it as
    `max_prompt_length + max_output_length`, which is only correct when the two
    caps were chosen to add up to the engine's limit.

    This is the budget `clip_agentic_trajectory` spends turn by turn, and the
    value the KV probe sizes the engine's activation peak against.
    """
    ingress_lifetime_cap: bool = False
    """Whether the dataset's regular per-publish ingress top-up stops once
    `n_versions * batch_size` groups have ever been granted (see
    `Simulator._grant_ingress_credits`).

    Off by default: no real system surveyed for this project tracks a
    lifetime admission budget -- each either submits a fixed-size batch
    every step unconditionally for as long as the step loop runs (verl v1,
    ROLL, OpenRLHF, legacy verl, SkyRL, NeMo-RL, TRL, prime-rl), or runs a
    continuous dispatcher explicitly stopped by its own "is there a next
    step" check (PSRL, AReaL, slime, Dressage) rather than a pre-allocated
    total. A real `n_versions`-step verl v1 run, measured against this cap
    on vs. off: span error -1.9% vs. +4.9%, but idle fraction 0.087 vs.
    0.048, mean running (busy) error -7.4% vs. -2.9%, mean KV util (busy)
    error -7.7% vs. -4.9% -- every metric but span moved closer to the real
    run with the cap off, because capped admission front-loads large bursts
    early (warmup credit plus publishes landing close together) and starves
    the run's final burst down to a handful of groups, which drains far
    faster than a real step-sized batch and leaves nothing generating
    through the last step's own training. Set this `true` to restore the
    capped behaviour for a policy whose real system is known to manage a
    bounded lifetime budget this way, once verified against its own
    telemetry the way verl v1's was here.
    """


@dataclass
class AdmissionControlConfig:
    """Gates applied when a request is offered to an instance."""

    # Off because KV capacity is the scheduler's constraint, not an admission
    # one. `_engine_step` already enforces it the way vLLM does, by
    # leaving a request that does not fit on the instance's waiting queue.
    reject_if_kv_full: bool = False
    reject_if_waiting: bool = False
    reject_if_running_full: bool = False


@dataclass
class KvCacheSizingConfig:
    """How to obtain `rollout.kv_blocks` instead of taking the literal value.

    `kv_blocks` is the denominator of every reported `kv_cache_usage`, so a
    placeholder rescales the whole KV curve and makes it incomparable with a
    measured one. Naming a `model_path` replaces it with the capacity a real
    vLLM engine allocates for the same deployment.
    """

    # A HuggingFace checkpoint directory. Required for either path below.
    model_path: str | None = None

    # True starts a real vLLM engine on a cache miss and reuses the cached block
    # count thereafter. False uses arithmetic over config.json, which is only
    # honest for a dense model: vLLM measures its peak-activation and non-torch
    # memory at startup, and a hybrid model's mamba page alignment cannot be
    # reconstructed from a config file.
    probe: bool = True

    # Cache key component. Two GPUs with equal memory differ in context size and
    # fragmentation, so a capacity measured on one is invalid for the other.
    gpu_name: str = "unknown"

    gpu_memory_mib: int = 97_871
    gpu_memory_utilization: float = 0.9
    tp_size: int = 1

    # `probe: false` only. Weight size normally comes from the checkpoint's
    # safetensors index. This is the fallback for a single-shard checkpoint.
    parameter_count: int | None = None
    non_kv_overhead_bytes: int = 0

    # max_model_len, max_num_seqs, max_num_batched_tokens, dtype and block_size
    # are read from job.*, rollout.* and rollout_cost.* rather than duplicated
    # here, so they cannot drift from the run they describe.


@dataclass
class RouterConfig:
    """Cross-instance routing: where a request waits, and who takes it.

    Field names follow the PSRL run's own
    `psrl.rollout_coordination.routing_strategy.*` keys wherever one exists, so
    a setting can be transcribed rather than translated.
    """

    eviction: str = "vllm_lru"
    """vllm_lru | longest_ctx | shortest_ctx | latest_deadline.

    Which resident the engine evicts when the KV pool cannot fund a decode
    step. Separate from `strategy` because the engine makes this call, not the
    router, and an experiment should be able to move one without the other.
    """
    strategy: str = "request_num_balance"
    """request_num_balance | round_robin | random | kv_cache_aware |
    prefix_aware | cache_aware_v1 | throughput_balance | length_aware |
    inventory_deadline | slack_lane | length_lane | tier_threshold.

    The default reproduces the former least-active selection exactly, so it is
    behaviour-preserving as well as what the matched PSRL run uses.
    """
    strategy_args: dict = field(default_factory=dict)
    """Per-strategy keyword arguments, e.g. cache_threshold for prefix_aware."""
    sort_key: str = "small_id"
    """Tie-break among same-version queued requests: small_id | short_length | long_length.

    `small_id` is arrival order, and it is the default because it is the only
    one of the three that does not make the result depend on how much of the
    dataset happens to be staged. A length key reorders the queue, so widening
    ingress changes which request is placed. The length keys remain available
    for studying that effect deliberately.
    """
    queue_window: int = 32
    """Queued requests a ranking strategy chooses among per placement.

    Only a strategy implementing `rank_queued` reads it. The default keeps the
    cost of a placement bounded when a backlog reaches several hundred requests.
    A strategy ordering the whole backlog needs it at least that wide.
    """
    max_concurrent_seqs_per_instance: int = 0
    """Router-side cap on requests one instance may hold. 0 disables the gate.

    Distinct from `rollout.max_concurrency`, which is vLLM's own max_num_seqs
    inside the engine. This one decides eligibility before the request is
    offered at all.
    """
    reject_on_waiting: bool = False
    """Whether the router skips an instance that already has a queue of its own."""
    reject_preempted_on_waiting: bool = False
    """Whether only preemption loopbacks skip instances with a local queue."""
    enable_group_sticky: bool = False
    """Pin a prompt group's responses to the instance that accepted the first.

    False matches the matched run, which scatters all 160 groups across both
    instances. Turning it on concentrates a group's KV so its siblings share
    the prompt prefix.
    """
    enable_trajectory_sticky: bool = False
    """Pin a resumed request back to the instance it was already on.

    Off by default: placement belongs to the routing strategy, and a blanket
    pin overrides what a cache-aware strategy would decide, making every arm
    measure the same behaviour. The ThunderAgent arm carries the paper's own
    affinity internally (an ACTIVE program returns to its own backend, a
    paused one is re-packed), so it does not need this flag. Set it True only
    to model a deployment that really does refuse to migrate a resumed
    trajectory.
    """
    max_waiting_after_preempt: int | None = None
    """Instance queue depth past which preempted requests return to the router.

    vLLM's `preemption_notification_threshold`: a preempted request is requeued
    locally first and only handed back once the local queue is congested,
    because requeueing into a congested instance makes it worse. None leaves
    every preemption local, which is the behaviour before this existed.
    """


@dataclass
class RolloutConfig:
    """Rollout engine knobs."""

    n_instances: int = 1
    token_budget: int = 8192
    kv_blocks: int = 100_000
    block_size: int = 16
    enable_prefix_caching: bool = True
    """Whether the engine reuses KV blocks across requests sharing a prefix.

    Defaults to True because real vLLM does: a default that disagrees with the
    simulated system is a silent bias. Turning it off leaves the pool doing
    block accounting and simply records no hashes, so nothing can hit. It is a
    data state rather than a second code path.
    """
    scheduling_policy: str = "fcfs"
    """`fcfs` | `priority`, matching vLLM's `Scheduler.policy`.

    `fcfs` serves `waiting` in arrival order and evicts the back of `running`.
    `priority` serves `waiting` by `(priority, arrival_time, rid)` and evicts
    the resident ranked worst by that same key, overriding any configured
    `eviction` strategy, which vLLM's own `priority` branch has no hook for.
    """
    mamba_cache_mode: str = "auto"
    """Mamba cache lifecycle for the linear-attention layers: auto | off | none | align.

    `auto` resolves to `off` for a dense model, and on a hybrid model to `align`
    with prefix caching or `none` without. An explicit `none` or `align` requires
    a hybrid model, and `align` requires `enable_prefix_caching`. `off` leaves the
    linear-state group disabled.
    """
    max_concurrency: int | None = None
    max_inflight: int | None = None
    """Cap on concurrently generating prompt groups the policy may admit."""
    max_active_trajectories: int = 0
    """Cap on responses admitted and still unfinished, tool waits included.

    Zero disables the limb. Models an agent deployment's docker container pool
    (`sandbox_config.max_parallel_tasks_per_worker` x agent nodes): a parked
    trajectory keeps its slot, a staged one that has not started holds none.
    Different from `max_inflight`, which is a policy admission bound, and from
    `router.max_concurrent_seqs_per_instance`, which caps requests on one
    instance and ignores tool waits. Must be 0 or at least `job.group_size`,
    because admission is atomic per prompt group.
    """
    session_scheduler: str = "passthrough"
    """passthrough | thunder_agent | thunder_agent_original | shadow_length_agent.

    Which sessions the agent proxy hangs and continues between turns. The
    default hangs nothing, so the agent proxy behaves exactly as it did
    before this knob existed. `thunder_agent_original` and
    `shadow_length_agent` also decide first placement and must be paired with
    `router.strategy: session_pinned`. See `component/agent/session/`.
    """
    session_scheduler_args: dict = field(default_factory=dict)
    """Per-scheduler keyword arguments, e.g. `buffer_per_session` for `thunder_agent`."""
    admission_control: AdmissionControlConfig = field(default_factory=AdmissionControlConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    livelock_rounds: int = 50
    kv_cache_sizing: KvCacheSizingConfig = field(default_factory=KvCacheSizingConfig)


@dataclass
class PlacementConfig:
    """How much of rollout's GPU budget training shares."""

    shared_gpus: int = 0
    """Leading rollout GPUs training also claims.

    Zero keeps the two sides on separate GPUs. The whole rollout budget is fully
    colocated. In between is hybrid, where only the instances on the shared GPUs
    sleep for each training step. Any value up to the smaller side is legal,
    including a prefix that splits a TP slot.
    """


@dataclass
class LifecycleConfig:
    """Seconds charged to each side's sleep and wake.

    Calibrated from the deployment, not fitted from a simulated span: under
    colocate only the two sums around a step are observable, so no run can
    separate these four from each other.
    """

    rollout_sleep_s: float = 0.0
    rollout_wake_s: float = 0.0
    training_sleep_s: float = 0.0
    training_wake_s: float = 0.0


@dataclass
class ElasticConfig:
    """Whether an elastic planner decides pod ownership and the awake set, and which one.

    Disabled by default, and while disabled the seam is never consulted: a run that
    does not set this is the static loop it always was. With `tp_degrees` set the run is
    a multi-TP fleet: every slot is pre-built and the planner picks which serve.
    """

    enabled: bool = False
    planner: str = "none"
    planner_args: dict = field(default_factory=dict)
    tp_degrees: list[int] | None = None
    n_gpus: int | None = None
    kv_blocks_per_tp: dict[int, int] = field(default_factory=dict)
    initial_tp: int | None = None


@dataclass
class TelemetryConfig:
    level: str = "standard"
    exclude: list[str] = field(default_factory=list)
    """Stream-name prefixes to drop at the source regardless of level, e.g. `instance` or `rollout_step`.

    A sweep that wants `request`/`train` but not the per-step streams sets this instead of lowering the
    level, so the manifest's gated values stay available and the engine still takes its batched path.
    """


@dataclass
class SimulateConfig:
    """Top-level simulation configuration."""

    rollout_cost: RolloutCostConfig = field(default_factory=RolloutCostConfig)
    # Any, because Hydra cannot compose a union of structured dataclasses. The group
    # node selected under `policy:` supplies the typed preset.
    policy: Any = field(default_factory=PsrlPolicyConfig)
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    training_cost: TrainingCostConfig = field(default_factory=TrainingCostConfig)
    sync_cost: SyncCostConfig = field(default_factory=SyncCostConfig)
    recompute_cost: RecomputeCostConfig = field(default_factory=RecomputeCostConfig)
    job: JobConfig = field(default_factory=JobConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    placement: PlacementConfig = field(default_factory=PlacementConfig)
    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)
    elastic: ElasticConfig = field(default_factory=ElasticConfig)
    output_dir: str = "outputs"
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    log_level: str = "INFO"
