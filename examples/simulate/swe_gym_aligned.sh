#!/usr/bin/env bash
# Simulate the PSRL SWE-gym agentic run that SimRL is aligned against.
#
# Every number below is transcribed from the run being matched:
#   psrl/examples/mini_swe/fsdp_qwen_4b_swe_gym.sh
# The workload comes from that run's own `route_trace.log`, because the simulator
# must see the same trajectories the real engines did; the config comes from the
# launch script. The two files describe one system, so a knob moved there has to
# move here too.
#
# WHAT THIS RUN IS: Qwen3.5-4B, FSDP2 with Ulysses sequence parallelism (sp=4,
# fsdp_size=8 on one 8-GPU node), staleness=1, 16 prompts x 16 responses per
# step, up to 50 agentic turns per trajectory, 2048 prompt / 30000 response
# token budget. The log directory holds only FIVE complete training steps: a
# sixth begins and the run was killed inside it, so N_VERSIONS=5.
#
# AGREEMENT (2026-11-05, after five simulator corrections: KV capacity, container
# pool, training token accounting, GDN kernel backend, packing). Five versions,
# 16 groups of 16:
#   span        16472 s vs 19171 s   (-14.1%)
#   train/step   2224.2 s vs 1883.9 s (+18.1%)
#   recompute/st  631.9 s vs  202.6 s (+211.9%)
#   peak running     21 vs 16        (+31.2%)
#   mean running      7.9 vs 8.9     (-11.7%, busy samples)
#   peak KV        0.101 vs 0.095    (+6.4%)
#   mean KV busy   0.031 vs 0.040    (-22.2%)
#   idle fraction  0.348 vs 0.520
# The occupancy half matches: the real run is 16 episodes per instance at a
# 9.5%-full KV cache, and so is this one. The training step is now within 18%.
# The span is not yet a clean verdict for two reasons: the recompute model
# overpredicts 3.1x (see below), and the real run spends 5,534 s in validation
# (2,561.8 s before training and 2,972.4 s after step 5, from
# MainRayTrainer.log), which this script does not simulate at all. The two
# errors partially cancel, which is why the span looks closer than either half.
#
# Five corrections produced this. The first was a capacity bug: the KV probe
# measured 8,166 blocks of the engine's own 528-token page (a hybrid model pads
# its mamba pages to the attention page), and the simulator applied that count
# to its configured 16-token page, a 33x under-sized cache. The old run's KV
# saturation and 0.0 idle were that bug, not the workload; `resolve_kv_blocks`
# now carries the probed page size and the simulator adopts it. The second was
# the agent fleet's container pool: `max_parallel_tasks_per_worker` is 32 and
# the two agent nodes keep separate /tmp slot pools, so psrl runs at most 64
# trajectories at once. The route trace confirms the ceiling (train and
# validation episodes each peak at exactly 64, never above), and
# `rollout.max_active_trajectories=64` reproduces it. The router's
# `max_concurrent_seqs_per_instance` is not a substitute: it caps generating
# requests, so every finished turn frees the instance for the next queued
# request and the engines never idle.
#
# The third was the training token accounting. verl builds a `(dp=2, sp=4)`
# mesh from the 8 training ranks (`get_data_parallel_size() = world // sp` in
# `workers/engine/fsdp/transformer_impl.py`), packs each DP replica's full
# sequences at `max_token_len = ppo_max_token_len_per_gpu * sp = 128,192`
# (`workers/engine/utils.py`), and slices each sequence across the four SP
# ranks. A rank therefore processes `total_tokens / world_size` local tokens
# (~900k), which the run's own metrics confirm: `global_seqlen/balanced_*` is
# ~3.6M per replica. The simulator partitioned across dp=8 *and* divided by
# sp=4, charging total/32 (234k) -- four times too little -- and was also
# handed max_tokens_per_rank=32,048 instead of the product. Both are fixed:
# `FsdpLatencyModel._microbatches` partitions across `dp // sp`, and this
# script passes `TOKEN_BUDGET * TRAINING_SP`. Train/step went from 140 s to
# 542 s; recompute from 40 s to 154 s. The workload itself matches: the four
# trained versions hold 256 episodes and ~7.0-7.6M tokens each, which is what
# this simulator plans per step.
#
# The fourth was the GDN kernel backend. The real actor workers logged "The
# fast path is not available ... Falling back to torch implementation":
# `causal_conv1d`/`fla` were not importable in those processes, so the 24 GDN
# layers ran transformers' pure-torch conv/delta-rule. The profiler ran with
# both libraries present. On one H20 at 32,768 tokens (backbone only, full
# gradient checkpointing) the same fwd+bwd takes 11.4 s with fla and 67.4 s with
# the fallback -- 5.91x, 34.9 vs 22.3 GiB. `gdn_impl` is a discrete cell
# selector (`fla` | `eager`); the eager cell was profiled in three additive
# grids and the combined artifact holds both. Train/step went 542 -> 1,092 s.
#
# The fifth was the batch layout. The actor runs `use_remove_padding=True`: each
# rank packs its sequence slices into one row and the attention reads
# cu_seqlens, while every earlier FSDP profile record was padded (`packing:
# bshd`). Measured with the same model and eager GDN at 4 x 8192: padded 26.9 s,
# packed 64.9 s -- 2.41x on the backbone; the profiler's whole step is 1.72x
# because the head and FSDP plumbing dilute it. `packing` is a discrete cell
# selector (`thd` | `bshd`), default `thd` because that is what verl runs; the
# thd cell was profiled in 8 candidates. Train/step went 1,092 -> 2,224 s
# against the real 1,884 s, i.e. +18.1% instead of -42.0%.
#
# What is left is not the backbone any more. The run's progress bars show 27-30
# microbatches per rank at 61-67 s each and a forward-only pass at 6.7 s per
# microbatch. The trainer's fused-CE head was measured at 2.5x the profiler's HF
# head, but that is +0.3 s per 8k tokens (~2% of a step), so the head is not the
# gap. The profiler's varlen pack is ~1.1x the real trainer's, which is the
# +18%. The larger modeling error now is `recompute_cost=training_forward`: it
# prices the log-prob pass as 1/4 of the training step by FLOP ratio, but this
# backend's backward is far more expensive than that ratio assumes -- the run
# measures the forward at 0.107 of the actor step (203 s vs 1,884 s), so the
# model returns 632 s. Calibrating it needs a measured forward-only component in
# the FSDP profile, not another kernel axis. A simulated episode still takes
# 319 s at the median (admit to completion) against 181 s in the real trace.
#
# THE LOG DIRECTORY IS POLLUTED. It was reused across runs on Oct 16, 17 and 21,
# so stale collector and worker logs sit beside the real run's. Three explicit
# selections are therefore required, and they are also the recipe for converting
# the real side for `srl-compare`:
#   * instances 0-3 only (the Oct 21 rollout engines; 4-7 were validation),
#   * TrainWorker_R[0-7] only (R8-R15 are Oct 17 leftovers),
#   * utc_offset_hours=8 explicitly (the inferred offset is 7.75 because the
#     last text line predates the last stats sample by ~21 minutes).
#
# WHAT IS NOT SIMULATED: the real run validates before training and every 5
# steps on four of the training node's GPUs. That wall-clock is absent from the
# simulation, so a span comparison includes a real cost the simulator never
# pays. Rollout and train-phase agreement are the numbers to trust first.
#
# The training step additionally carries the Ulysses GDN convolution-prefix
# exchange, which the profiling wrapper does not model; see
# `srl/profiler/adapters/fsdp/ulysses.py`.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

PSRL_LOG_DIR="${PSRL_LOG_DIR:-/apdcephfs_zwfy10_303541817/share_303541817/lhy/psrl/examples/mini_swe/fsdp_psrl_log/GRPO-Qwen3.5-4B-swe_gym-fsdp2-staleness_1}"
MODEL_PATH="${MODEL_PATH:-/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3.5-4B}"
TRACE="${TRACE:-${ROOT_DIR}/outputs/workload/swe_gym_aligned/agentic.jsonl}"
# psrl.rollout_n in the launch script.
export GROUP_SIZE="${GROUP_SIZE:-16}"

# The trace is the real run's own trajectories, parsed from route_trace.log.
# Groups outside the requested sibling count (validation's smaller rollout_n)
# are dropped by the extractor, so this cannot silently mix the two.
if [[ ! -f "${TRACE}" ]]; then
    if [[ ! -d "${PSRL_LOG_DIR}" ]]; then
        echo "Missing both the cached trace and the PSRL log directory." >&2
        echo "  trace:    ${TRACE}" >&2
        echo "  log dir:  ${PSRL_LOG_DIR}" >&2
        exit 1
    fi
    echo "Extracting the agentic workload trace from ${PSRL_LOG_DIR}..."
    python - "${PSRL_LOG_DIR}" "${TRACE}" "${GROUP_SIZE}" <<'PYTRACE'
import sys

from srl.telemetry.psrl_log import extract_agentic_workload_trace
from srl.workload.agentic import read_agentic_trace

path = extract_agentic_workload_trace(sys.argv[1], sys.argv[2], group_size=int(sys.argv[3]))
groups = read_agentic_trace(path)
if len(groups) < 20:
    raise SystemExit(
        f"Only {len(groups)} groups survived the group_size filter; the log dir or "
        "group_size is probably wrong."
    )
print(f"Wrote {path}: {len(groups)} groups of {sys.argv[3]}")
PYTRACE
fi

# --- transcribed from fsdp_qwen_4b_swe_gym.sh --------------------------------
# data.train_batch_size=16 prompts per step.
export BATCH_SIZE="${BATCH_SIZE:-16}"
# trainer.total_training_steps=200, but only five completed before the kill.
export N_VERSIONS="${N_VERSIONS:-5}"
# GEN_INSTANCES = (1 node * 8 GPUs) / (GEN_TP=2 * GEN_PP=1) = 4.
export N_INSTANCES="${N_INSTANCES:-4}"
export ROLLOUT_TP="${ROLLOUT_TP:-2}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
export MAX_OUTPUT_LENGTH="${MAX_OUTPUT_LENGTH:-30000}"
# rollout.max_num_batched_tokens = max_prompt_length + max_response_length.
export TOKEN_BUDGET="${TOKEN_BUDGET:-32048}"
# vLLM's own max_num_seqs, left at the engine default by the real script.
export MAX_CONCURRENCY="${MAX_CONCURRENCY:-1024}"
# psrl.rollout_coordination.routing_strategy.max_concurrent_seqs_per_instance.
# This is the router's cap, so it decides eligibility before a request is
# offered and a rejected request dwells in the router queue. The real run never
# reaches it: its episode count is bounded far below 40 per instance.
export ACTIVE_CAP="${ACTIVE_CAP:-40}"

# Docker containers the agent fleet runs at once: 32 per AgentLoopWorker
# (`sandbox_config.max_parallel_tasks_per_worker`) times two agent nodes
# (AGENT_LOOP_WORKERS, from AGENT_NODE_IPS). The slot lock lives in the node's
# own /tmp, so each node keeps an independent pool and the deployment ceiling
# is 64. The route trace confirms it: episodes peak at exactly 64 concurrent,
# for training groups and validation groups separately and together.
export MAX_ACTIVE_TRAJECTORIES="${MAX_ACTIVE_TRAJECTORIES:-64}"
# psrl.staleness=1.
export POLICY="${POLICY:-psrl}"
export POLICY_STALENESS="${POLICY_STALENESS:-1}"

# Training mesh: FSDP2 with fsdp_size=8 and Ulysses sequence parallel 4.
export TRAINING_BACKEND=fsdp
export TRAINING_DP="${TRAINING_DP:-8}"
export SHARD_SIZE="${SHARD_SIZE:-8}"
export REPLICATE_SIZE="${REPLICATE_SIZE:-1}"
export TRAINING_SP="${TRAINING_SP:-4}"
# use_dynamic_bsz=True with ppo_max_token_len_per_gpu=32048. verl packs with
# `max_token_len = ppo_max_token_len_per_gpu * sp_size`
# (`third_party/verl/verl/workers/engine/utils.py`), so the budget the cost model
# must be given is the product: a rank holds full sequences up to 128,192 tokens
# and Ulysses slices each one across the four SP ranks for the model body.
export BATCHING_MODE="${BATCHING_MODE:-token_budget}"
export MAX_TOKENS_PER_RANK="${MAX_TOKENS_PER_RANK:-$((TOKEN_BUDGET * TRAINING_SP))}"
export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
export ACTIVATION_RECOMPUTE="${ACTIVATION_RECOMPUTE:-full}"
# The run's actor workers could not import causal_conv1d/fla and logged
# "The fast path is not available ... Falling back to torch implementation", so
# their GDN layers ran the pure-torch kernels. The artifact must hold that cell.
export TRAINING_GDN_IMPL="${TRAINING_GDN_IMPL:-eager}"
# The actor runs `use_remove_padding=True`: each rank packs its sequence slices
# into one row and the attention reads cu_seqlens. With the eager GDN backend the
# packed step is ~1.7x the padded one, so the artifact must hold the thd cell.
export TRAINING_PACKING="${TRAINING_PACKING:-thd}"
export TRAINING_ARTIFACT="${TRAINING_ARTIFACT:-${ROOT_DIR}/outputs/cost/qwen35_4b/training_fsdp.json}"

# The log-prob forward pass is priced from the artifact's measured forward-only
# component. The FLOP-derived fraction (training_forward) assumes the backward is
# twice the forward; this backend's is far more expensive, so the real forward is
# 0.107 of the actor step, not 0.25.
export RECOMPUTE_MODEL="${RECOMPUTE_MODEL:-training_forward_fitted}"

# Rollout cost from a vLLM profile at the deployment's TP degree.
export ROLLOUT_MODEL="${ROLLOUT_MODEL:-psrl}"
export ROLLOUT_ARTIFACT="${ROLLOUT_ARTIFACT:-${ROOT_DIR}/outputs/cost/qwen35_4b/rollout_psrl.json}"

# KV denominator measured by a real vLLM engine at the run's own TP and memory
# utilization (gen_actor_rollout_ref.rollout.gpu_memory_utilization=0.8).
export KV_MODEL_PATH="${KV_MODEL_PATH:-${MODEL_PATH}}"
export KV_GPU_MEMORY_UTILIZATION="${KV_GPU_MEMORY_UTILIZATION:-0.8}"

export WORKLOAD=agentic_trace
export OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/simulate/swe_gym_aligned}"

# Appended, not assigned: a caller studying one knob passes it in
# EXTRA_OVERRIDES, and overwriting here discards it silently.
# A training step here accumulates ~30 microbatches at the deployment's per-rank
# budget, past the profiled [1,4] grid. The fitted form is exactly linear in the
# microbatch count, and the artifact documents upward extrapolation of it as
# defensible (measured median error 7.7% at a 4x stretch on the 8B sweep). The
# sequences-per-microbatch feature is only a guard; real ragged batches pack more
# short sequences than the uniform profiling batch does, so it is permitted too.
export EXTRA_OVERRIDES="workload.trace.path=${TRACE} policy.staleness=${POLICY_STALENESS} log_agent_turns=true rollout.max_concurrency=${MAX_CONCURRENCY} rollout.router.max_concurrent_seqs_per_instance=${ACTIVE_CAP} rollout.max_active_trajectories=${MAX_ACTIVE_TRAJECTORIES} training_cost.sequence_parallel=${TRAINING_SP} training_cost.gdn_impl=${TRAINING_GDN_IMPL} training_cost.packing=${TRAINING_PACKING} training_cost.optimizer_offload=true training_cost.extrapolate=[num_microbatches,sequences_per_microbatch] ${EXTRA_OVERRIDES:-}"

bash "${SCRIPT_DIR}/simulate.sh"
