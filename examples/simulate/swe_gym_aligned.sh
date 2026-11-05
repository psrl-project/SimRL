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
# AGREEMENT (2026-11-05, after three simulator corrections). Five versions,
# 16 groups of 16:
#   span        11319 s vs 19171 s   (-41.0%)
#   train/step    542.0 s vs 1883.9 s (-71.2%)
#   recompute/st  154.0 s vs  202.6 s (-24.0%)
#   peak running     21 vs 16        (+31.2%)
#   mean running      8.6 vs 8.9     (-3.7%, busy samples)
#   peak KV        0.097 vs 0.095    (+2.5%)
#   mean KV busy   0.037 vs 0.040    (-8.8%)
#   idle fraction  0.122 vs 0.520
# The occupancy half matches: the real run is 16 episodes per instance at a
# 9.5%-full KV cache, and so is this one. The span is short for two measured
# reasons, not one: the training step is still ~3.5x cheaper than the real one,
# and the real run spends 5,534 s in validation (2,561.8 s before training and
# 2,972.4 s after step 5, from MainRayTrainer.log), which this script does not
# simulate at all.
#
# Three corrections produced this. The first was a capacity bug: the KV probe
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
# 542 s against the real 1,884 s; recompute from 40 s to 154 s against 203 s.
# The workload itself matches: the four trained versions hold 256 episodes and
# ~7.0-7.6M tokens each, which is what this simulator plans per step.
#
# The remaining 3.5x is a kernel-backend mismatch, verified on 2026-11-05. The
# real run's actor workers logged "The fast path is not available ... Falling
# back to torch implementation" at model load: `causal_conv1d`/`fla` were not
# importable in those processes, so the 24 GDN (linear-attention) layers ran
# transformers' pure-torch `torch_chunk_gated_delta_rule` and
# `torch_causal_conv1d`. The profiler ran with both libraries present, so its
# cell measured the fla kernel. On one H20 at 32,768 tokens (backbone only,
# full gradient checkpointing) the same fwd+bwd takes 11.4 s with fla and
# 67.4 s with the torch fallback -- 5.91x, and 34.9 vs 22.3 GiB. Scaling the
# fallback to this run's ~905k local tokens per rank gives ~1,900 s per step,
# against the measured `timing_s/update_actor` of 1,778-2,006 s: the mismatch
# accounts for essentially the whole remaining gap. The forward-only log-prob
# pass shows the same effect more mildly (189-210 s vs the model's ~136 s
# forward share), because it runs the same slower GDN kernels once rather than
# three times. The profile must be taken with the deployment's kernel path
# (refit this cell with the fallback, or carry the backend as a cell selector)
# before the training side can be called aligned. There is a smaller residual
# on the rollout side too: a simulated episode takes 319 s at the median
# (admit to completion) against 181 s in the real trace.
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
export TRAINING_ARTIFACT="${TRAINING_ARTIFACT:-${ROOT_DIR}/outputs/cost/qwen35_4b/training_fsdp.json}"

# The log-prob forward pass is priced as a fraction of the same fitted step; the
# real run spends roughly two minutes per step on it.
export RECOMPUTE_MODEL="${RECOMPUTE_MODEL:-training_forward}"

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
export EXTRA_OVERRIDES="workload.trace.path=${TRACE} policy.staleness=${POLICY_STALENESS} log_agent_turns=true rollout.max_concurrency=${MAX_CONCURRENCY} rollout.router.max_concurrent_seqs_per_instance=${ACTIVE_CAP} rollout.max_active_trajectories=${MAX_ACTIVE_TRAJECTORIES} training_cost.sequence_parallel=${TRAINING_SP} training_cost.gdn_impl=${TRAINING_GDN_IMPL} training_cost.optimizer_offload=true training_cost.extrapolate=[num_microbatches,sequences_per_microbatch] ${EXTRA_OVERRIDES:-}"

bash "${SCRIPT_DIR}/simulate.sh"
