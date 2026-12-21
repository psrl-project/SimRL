#!/usr/bin/env bash
# Simulate the Qwen3.5-9B SkyRL-293 SWE-Gym run (verl V1 separate_async).
#
# Transcribed from the deployment this repo's docs call the 9B SWE run:
#   * rollout: 4 vLLM replicas, TP2 each, one 8-GPU host
#     (--max-model-len 262144, --max-num-batched-tokens 16384,
#     --gpu-memory-utilization 0.8, chunked prefill, prefix caching, fcfs,
#     FULL_AND_PIECEWISE cudagraphs)
#   * training: Megatron TP2 PP1 CP2 -> DP4 over 2 nodes x 8 GPUs
#   * agent loop: 2 workers x 32 slots = 64 concurrent episodes
#   * per step: 32 prompt groups x n=16 = 512 trajectories
#   * data caps: prompt 10240, response 251904
#   * off-policy: warmup 2 batches, threshold 3, strategy drop
#
# The workload trace comes from the run's own agent_turns_pid*.jsonl, converted
# with `python -m examples.mini_swe.agentic_trace --group-size 16` in the verl
# checkout. Pass its path as the first argument or in TRACE.
#
# KV POOL. `rollout.kv_blocks` is the denominator of every simulated KV
# utilization, and this model makes it easy to get wrong: Qwen3.5-9B is hybrid
# (8 full-attention layers, 24 linear-attention), so the KV pool is a unified
# page covering attention and linear-state blocks. The defaults below are the
# measured probe capacity: 7,904 blocks of 528 tokens (about 4.17M tokens).
# Point KV_CALIBRATE_DIR at a run's telemetry directory to derive the block
# count from that run's own gauge instead; the quantum in stats_r*.jsonl is
# 1/num_gpu_blocks exactly.
#
# MAMBA CACHE. The deployment enables prefix caching, so `auto` would resolve to
# `align` for a hybrid model. This script does not set KV_MODEL_PATH, so the
# model architecture is unknown and `auto` resolves to `off`; pass
# MAMBA_CACHE_MODE=align explicitly to run the linear-state lifecycle.
#
# TRAINING COST is a measured constant: the fitted Megatron artifact for this
# mesh does not exist (the training mesh is CP2, which the hydraulis model
# cannot represent), so the step time is the run's own mean
# timing_s/update_actor plus a fixed recompute per token.
#
# Usage:
#   TRACE=/path/to/agentic.jsonl bash examples/simulate/sky_swe_9b.sh
#   KV_PROBE_FILE=outputs/probe/qwen35_9b/kv_capacity.json bash examples/simulate/sky_swe_9b.sh $TRACE
#   KV_CALIBRATE_DIR=$VERL_TELEMETRY_LOG_DIR bash examples/simulate/sky_swe_9b.sh $TRACE
#
# KV_PROBE_FILE comes from examples/profile/kv/kv_capacity.sh, which measures the
# real engine's context capacity. KV_CALIBRATE_DIR instead infers the block count
# from a finished run's usage quantum and uses that count directly; prefer the
# probe when you can spare two GPUs for five minutes.
#
# Everything can be overridden through the usual simulate.sh environment
# variables; EXTRA_OVERRIDES is appended last.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

TRACE="${1:-${TRACE:-}}"
if [[ -z "${TRACE}" ]]; then
    echo "usage: TRACE=<agentic trace jsonl> bash ${BASH_SOURCE[0]}" >&2
    echo "       (convert with examples.mini_swe.agentic_trace --group-size 16)" >&2
    exit 2
fi

export WORKLOAD="${WORKLOAD:-agentic_trace}"
export POLICY="${POLICY:-verl_v1}"
export ROLLOUT_MODEL="${ROLLOUT_MODEL:-psrl}"
export ROLLOUT_TP="${ROLLOUT_TP:-2}"
export ROLLOUT_ARTIFACT="${ROLLOUT_ARTIFACT:-${ROOT_DIR}/outputs/cost/qwen35_9b/rollout_psrl.json}"

export N_VERSIONS="${N_VERSIONS:-10}"
export BATCH_SIZE="${BATCH_SIZE:-32}"
export GROUP_SIZE="${GROUP_SIZE:-16}"
export N_INSTANCES="${N_INSTANCES:-4}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-10240}"
export MAX_OUTPUT_LENGTH="${MAX_OUTPUT_LENGTH:-251904}"
export TOKEN_BUDGET="${TOKEN_BUDGET:-16384}"

# Training is priced by the fitted Hydraulis artifact for this model, at the
# deployment's real mesh: Megatron TP2 PP1 CP2 -> DP4 on 16 GPUs. The artifact
# was fitted at cp == 1, so cp=2 is an analytical projection; allow_context_parallel
# is what permits that query.
export TRAINING_COST_MODEL="${TRAINING_COST_MODEL:-hydraulis}"
# conf/training.sh switches to the artifact-backed model whenever an artifact path
# is set, regardless of TRAINING_COST_MODEL. Default the path only for hydraulis,
# so TRAINING_COST_MODEL=fixed really stays fixed.
if [[ "${TRAINING_COST_MODEL}" == "hydraulis" ]]; then
    export TRAINING_ARTIFACT="${TRAINING_ARTIFACT:-${ROOT_DIR}/outputs/cost/qwen35_9b/training_hydraulis.json}"
fi
export TRAINING_TP="${TRAINING_TP:-2}"
export TRAINING_PP="${TRAINING_PP:-1}"
export TRAINING_CP="${TRAINING_CP:-2}"
export TRAINING_DP="${TRAINING_DP:-4}"
export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
# verl multiplies ppo_max_token_len_per_gpu by sp_size (= TP), so 65536 -> 131072.
export MAX_TOKENS_PER_MICROBATCH="${MAX_TOKENS_PER_MICROBATCH:-131072}"
export ACTIVATION_RECOMPUTE="${ACTIVATION_RECOMPUTE:-full}"
# The real batches exceed the fitted token range; name the features explicitly
# instead of letting the strict domain check reject the run. Only the fitted
# training model owns an `extrapolate` key, so it is set for hydraulis only.
if [[ "${TRAINING_COST_MODEL}" == "hydraulis" ]]; then
    export EXTRAPOLATE="${EXTRAPOLATE:-[tokens,sum_squared_tokens,pipeline_slots,activation_bytes]}"
fi
export TRAINING_LATENCY_S="${TRAINING_LATENCY_S:-520.1}"
# FixedRecomputeCost divides by DP, so this is the *serial* per-token rate: the
# measured 171.9 s/step at DP=4 over the batch's token count, times 4.
export RECOMPUTE_TIME_PER_TOKEN="${RECOMPUTE_TIME_PER_TOKEN:-5.40e-5}"

export NUM_WARMUP_BATCHES="${NUM_WARMUP_BATCHES:-2}"
export MAX_OFF_POLICY_THRESHOLD="${MAX_OFF_POLICY_THRESHOLD:-3}"
export MAX_OFF_POLICY_STRATEGY="${MAX_OFF_POLICY_STRATEGY:-drop}"

export JOB_MAX_MODEL_LEN="${JOB_MAX_MODEL_LEN:-262144}"
export ROLLOUT_BLOCK_SIZE="${ROLLOUT_BLOCK_SIZE:-528}"
# No engine-side sequence cap: the deployment passes --max-num-seqs 256, but this
# study varies the placement policy, and an artifact cap would decide how many
# requests an instance may hold before the policy is consulted. The KV pool is
# the only limit, as it is physically.
export ROLLOUT_MAX_CONCURRENCY="${ROLLOUT_MAX_CONCURRENCY:-null}"
# No container-pool limb either: every admitted trajectory holds a slot, so a cap
# here would gate admission independently of both KV and the router. Zero disables.
export MAX_ACTIVE_TRAJECTORIES="${MAX_ACTIVE_TRAJECTORIES:-0}"

kv_blocks_from_gauge() {
    local dir="$1"
    python3 - "${dir}" <<'PY'
import glob
import json
import os
import sys
from collections import Counter

log_dir = sys.argv[1]
values = set()
for path in sorted(glob.glob(os.path.join(log_dir, "stats_r*.jsonl"))):
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            usage = row.get("kv_cache_usage", 0.0)
            if usage > 0:
                values.add(round(usage, 9))
values = sorted(values)
if len(values) < 2:
    sys.exit("no nonzero kv_cache_usage samples to read a block quantum from")
steps = [round(b - a, 9) for a, b in zip(values, values[1:])]
quantum = Counter(steps).most_common(1)[0][0]
print(round(1.0 / quantum))
PY
}

if [[ -n "${KV_PROBE_FILE:-}" ]]; then
    # A measured capacity wins: it comes from the real deployment's own usage gauge
    # (examples/profile/kv/kv_capacity.sh), not from a per-block assumption. The
    # unified block count is used directly; capacity_tokens / block_size is only
    # the fallback for an older file without num_gpu_blocks.
    KV_BLOCKS="$(python3 - "${KV_PROBE_FILE}" "${ROLLOUT_BLOCK_SIZE}" <<'PY'
import json
import sys

path, default_block_size = sys.argv[1], int(sys.argv[2])
data = json.load(open(path))
if data.get("num_gpu_blocks"):
    print(int(data["num_gpu_blocks"]))
else:
    print(int(data["capacity_tokens"]) // default_block_size)
PY
)"
    echo "KV pool: measured capacity ${KV_PROBE_FILE} -> kv_blocks=${KV_BLOCKS} (${ROLLOUT_BLOCK_SIZE}-token blocks)"
elif [[ -n "${KV_CALIBRATE_DIR:-}" ]]; then
    KV_BLOCKS="$(kv_blocks_from_gauge "${KV_CALIBRATE_DIR}")"
    echo "KV pool: ${KV_BLOCKS} gauge blocks -> kv_blocks=${KV_BLOCKS}"
else
    KV_BLOCKS="${KV_BLOCKS:-7904}"
fi

# Only the fitted model has an `allow_context_parallel` key; the fixed/linear
# presets are struct configs and reject unknown overrides.
ALLOW_CP_OVERRIDE=""
if [[ "${TRAINING_COST_MODEL}" == "hydraulis" ]]; then
    ALLOW_CP_OVERRIDE="training_cost.allow_context_parallel=true training_cost.allow_pp_extrapolation=true"
fi

export OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/simulate/sky_swe_9b}"
export EXTRA_OVERRIDES="workload.trace.path=${TRACE} \
job.max_model_len=${JOB_MAX_MODEL_LEN} \
rollout.kv_blocks=${KV_BLOCKS} \
rollout.block_size=${ROLLOUT_BLOCK_SIZE} \
rollout.mamba_cache_mode=${MAMBA_CACHE_MODE:-auto} \
rollout.max_concurrency=${ROLLOUT_MAX_CONCURRENCY} \
rollout.max_active_trajectories=${MAX_ACTIVE_TRAJECTORIES} \
policy.num_warmup_batches=${NUM_WARMUP_BATCHES} \
policy.max_off_policy_threshold=${MAX_OFF_POLICY_THRESHOLD} \
policy.max_off_policy_strategy=${MAX_OFF_POLICY_STRATEGY} \
${ALLOW_CP_OVERRIDE} \
sync_cost.sync_time=${SYNC_TIME_S:-2.5} \
${EXTRA_OVERRIDES:-}"

bash "${SCRIPT_DIR}/simulate.sh"
