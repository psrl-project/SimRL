#!/usr/bin/env bash
# Simulate the PSRL SWE-gym agentic run on SWE-agent-LM-7B (Megatron, TP1 rollout).
#
# Transcribed from psrl's
#   examples/mini_swe/sticky_thunder_agent_kv_aware_GRPO-SWE-agent-LM-7B-swe_gym-megatron-staleness_1
# and the matching launch config in that run's top-level log. The workload comes
# from the run's own route_trace.log, because the simulator has to see the same
# trajectories the real engines did.
#
# WHY THIS RUN IS DIFFERENT FROM `swe_gym_aligned.sh`: the 4B deployment runs
# TP2 with a hybrid-attention model and a measured KV pool it never fills (mean
# usage 3.9%). This one is a dense 7B at TP1 with gpu_memory_utilization=0.6,
# which leaves far less cache per GPU, and it runs 512 concurrent episodes
# rather than 64. Both differences push the fleet toward KV saturation, which is
# the regime the session scheduler and the cache-aware router exist for.
#
# Measured facts this script reproduces:
#   * 8 rollout instances, one GPU each (deployment.n_rollout_instances=8,
#     rollout.tensor_model_parallel_size=1).
#   * rollout.prompt_length=4096, response_length=16384, so max_model_len 20480;
#     max_num_batched_tokens=20480, max_num_seqs=1024.
#   * rollout.n=8, data.train_batch_size=32 -> 256 responses per step.
#   * psrl.staleness=1, staleness_buffer_entries=32.
#   * Peak concurrent episodes 512, measured from route_trace.log's own
#     route/pop pairs; episode span p50 162 s.
#   * Training: Megatron, TP1 PP3 CP2 over 3 nodes x 8 GPUs, so dp=4.
#   * Only two training steps completed before the job was stopped; a third
#     began. N_VERSIONS=2.
#
# WHAT IS NOT MODELLED: the run's own validation (24 validate instances) and the
# Megatron training cost. The training step is a measured constant (208 s, the
# mean of the two steps' old_log_prob + update_actor), not a fitted model: the
# question here is whether the rollout scheduling policies pay off, and a fitted
# per-TP Megatron artifact for this model does not exist yet.
# KERNEL-COMPOSED ROLLOUT. `ROLLOUT_MODEL=composed` replaces the end-to-end psrl fit
# with a sum of measured kernel tables (no rollout refit per model or GPU):
#   KERNEL_ROOT=outputs/profile/swe_agent_lm_7b/kernel_tp1/kernel GPU=h20 \
#     ROLLOUT_MODEL=composed bash examples/simulate/swe_gym_7b.sh
# Tables come from `examples/profile/kernel/profile_swe_agent_lm_7b.sh` (TP=1, the
# deployment's degree). Validated against this run's own vLLM profile (71,779
# iterations): decode MRE 5.3%, mixed 1.7%, prefill 2.8%, every median ratio within
# 1.1% of 1 -- the end-to-end fit scores 6.4/1.3/2.2% on the same buckets, so the two
# are on par in-domain. End to end on this trace they agree too: composed span 903 s
# vs 894 s, busy 64.0% vs 63.2%, mean running 7.44 vs 7.19, mean KV 0.098 vs 0.093,
# peak KV 0.723 vs 0.738, same peak running (64, the container-pool cap).
# Everything below about Megatron training is unchanged: no fitted per-TP Megatron
# artifact for this model exists, so the training step is still a measured constant.
#
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

PSRL_LOG_DIR="${PSRL_LOG_DIR:-/apdcephfs_zwfy10_303541817/share_303541817/lhy/psrl/examples/mini_swe/megatron_psrl_log/sticky_thunder_agent_kv_aware_GRPO-SWE-agent-LM-7B-swe_gym-megatron-staleness_1}"
# Exported, not merely set: `simulate.sh` reads MODEL_PATH from its own environment, and the
# composed rollout model needs the checkpoint to derive GEMM shapes and layer kinds.
export MODEL_PATH="${MODEL_PATH:-/apdcephfs_zwfy10/share_303541817/lhy/models/SWE-agent-LM-7B}"
TRACE="${TRACE:-${ROOT_DIR}/outputs/workload/swe_gym_7b/agentic.jsonl}"
export GROUP_SIZE="${GROUP_SIZE:-8}"

if [[ ! -f "${TRACE}" ]]; then
    if [[ ! -d "${PSRL_LOG_DIR}" ]]; then
        echo "Missing both the cached trace and the PSRL log directory." >&2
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

# --- transcribed from the run's config --------------------------------------
export BATCH_SIZE="${BATCH_SIZE:-32}"
export N_VERSIONS="${N_VERSIONS:-2}"
export N_INSTANCES="${N_INSTANCES:-8}"
export ROLLOUT_TP="${ROLLOUT_TP:-1}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
export MAX_OUTPUT_LENGTH="${MAX_OUTPUT_LENGTH:-16384}"
export TOKEN_BUDGET="${TOKEN_BUDGET:-20480}"
export MAX_CONCURRENCY="${MAX_CONCURRENCY:-1024}"
# routing_strategy.max_concurrent_seqs_per_instance, which the run leaves at 1024.
export ACTIVE_CAP="${ACTIVE_CAP:-1024}"
# Peak concurrent episodes in route_trace.log, i.e. the agent fleet's container
# pool as this deployment actually sized it.
export MAX_ACTIVE_TRAJECTORIES="${MAX_ACTIVE_TRAJECTORIES:-512}"
export POLICY="${POLICY:-psrl}"
export POLICY_STALENESS="${POLICY_STALENESS:-1}"

# Training: Megatron TP1/PP3/CP2 over 24 GPUs, and a measured per-step constant.
# See the header for why this is not a fitted artifact.
export TRAINING_BACKEND=fixed
export TRAINING_LATENCY_S="${TRAINING_LATENCY_S:-208}"
export TRAINING_TP="${TRAINING_TP:-1}"
export TRAINING_PP="${TRAINING_PP:-3}"
export TRAINING_DP="${TRAINING_DP:-4}"
export TRAINING_CP="${TRAINING_CP:-2}"

export ROLLOUT_MODEL="${ROLLOUT_MODEL:-psrl}"
export ROLLOUT_ARTIFACT="${ROLLOUT_ARTIFACT:-${ROOT_DIR}/outputs/cost/swe_agent_lm_7b/rollout_psrl_tp1.json}"

# KV denominator measured by a real vLLM engine at the run's own TP and memory
# utilization (rollout.gpu_memory_utilization=0.6).
export KV_MODEL_PATH="${KV_MODEL_PATH:-${MODEL_PATH}}"
export KV_GPU_MEMORY_UTILIZATION="${KV_GPU_MEMORY_UTILIZATION:-0.6}"
export KV_TP="${KV_TP:-1}"

export WORKLOAD=agentic_trace
export OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/simulate/swe_gym_7b}"

# Appended, not assigned: a caller studying one knob passes it in
# EXTRA_OVERRIDES, and overwriting here would discard it silently.
export EXTRA_OVERRIDES="workload.trace.path=${TRACE} policy.staleness=${POLICY_STALENESS} telemetry.level=full rollout.max_concurrency=${MAX_CONCURRENCY} rollout.router.max_concurrent_seqs_per_instance=${ACTIVE_CAP} rollout.max_active_trajectories=${MAX_ACTIVE_TRAJECTORIES} ${EXTRA_OVERRIDES:-}"

bash "${SCRIPT_DIR}/simulate.sh"
