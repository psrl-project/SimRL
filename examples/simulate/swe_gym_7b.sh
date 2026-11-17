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
#   * rollout.prompt_length=4096, response_length=16384, max_num_batched_tokens=
#     20480 with chunked prefill on. The engine's own context limit is 32768, not
#     the 20480 sum of the two caps: the run overrides max_position_embeddings to
#     32768 (hydra config 2026-08-03/22-15-28), and route_trace.log's own
#     prompt+response totals reach exactly 32768, with 18.4% of generations above
#     20480 tokens of context. MAX_MODEL_LEN carries that fact into the sim as the
#     agentic turn budget (the vLLM profile grid needed it too; the KV probe
#     measured the same 46,641 blocks at either value).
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
# deployment's degree); no rollout refit is needed for a new model or GPU.
# Everything below about Megatron training is unchanged: no fitted per-TP Megatron
# artifact for this model exists, so the training step is still a measured constant.
#
# ROLLOUT COST MODEL, REFIT 2026-11-10. The fit now describes this deployment:
#   * Scheduler mode. The run used psrl's vendored vLLM 0.22.1, where
#     `SchedulerConfig.async_scheduling` defaults to None and only an explicit
#     True selects AsyncScheduler; psrl and verl never pass --async-scheduling.
#     The deployment therefore ran the synchronous scheduler, and both sweeps are
#     configured that way (the repo default, on, matches the 4B run's vLLM 0.26).
#   * Context range. `max-model-len` is 32768 (the run overrides
#     max_position_embeddings); the sweep had been serving 20480, the sum of the
#     prompt and response caps, so no row priced a 20k-32k context. New prefill
#     points at 8192/16384/24576/31744 and decode points to a 32768-token context.
#     A prompt of exactly 32768 is rejected by vLLM (no room for a generated
#     token), hence 31744.
#   * Warm prefix. `swe_agent_lm_7b_tp1_warm_prefix.yaml` measures a small chunk
#     against an already-cached 4k-30k prefix, the resumed-turn shape.
#   141,861 observations. In-domain MRE: decode 8.0%, mixed 9.9% (451 rows),
#   prefill 4.1% (132 rows).
#
# ALIGNMENT (2 versions, 64 training groups = the run's 512 training
# trajectories; KV base fixed at the deployment's own 40,360 blocks rather than
# the 0.6 probe's 46,641 -- see `swe-gym-7b-kv-base-is-40360-not-46641`).
# `examples/analysis/agentic_alignment_table.py` reproduces this table:
#
#   metric                  real (training window)   psrl refit   composed
#   rollout span            525 s of the 733 s window  592 s        598 s
#                           (one 208 s training step    (+13%)       (+14%)
#                           is inside the window)
#   busy fraction           78.6%                     83.8%        83.0%
#   mean running (tw)       17.9                      10.5         10.1
#   mean running (busy)     22.8                      15.7         15.4
#   mean KV (tw)            0.333                     0.205        0.201
#   mean KV (busy)          0.424                     0.311        0.307
#   peak KV                 0.965                     0.936        0.942
#   per-turn service, p50   5.0 s                     2.62 s       2.54 s
#   per-turn service, p90   17.0 s                    12.0 s       11.8 s
#
# Busy fraction and peak KV match; the engine holds about two thirds of the
# deployment's concurrent requests, and that is the one gap left. It is a step
# cost, not a knob: priced at the depth a decode step actually sees (16.6k
# tokens, token-weighted; the median turn ends at 12.8k) the fitted model lands
# at 0.72-0.83 of the deployment's own `avg_itl` across one to 64 concurrent
# requests per instance. The composed (kernel-sum) model, which has no scheduler
# term at all, agrees with the fit end to end to within 3%, so the residual is
# not something to tune in the fit -- two models 35% apart in step time cannot
# both be 2x wrong.
#
# WHAT WAS RULED OUT (2026-11-11, probes under outputs/profile/swe_agent_lm_7b/_probe022):
#   * vLLM version. Profiled with psrl's own vendored 0.22.1, the deployment's
#     engine version: 5.98 ms per token at one request and a 12.3k context
#     (median ITL 13.28 ms at 16), against this repo's 0.26 sync profile's 5.85
#     and 13.53. The versions agree.
#   * LMCache. The run enabled vLLM KV offloading (`kv_offloading_backend=lmcache`,
#     100 GB, chunk 256) and 94.1% of its routed requests found blocks in that
#     tier. Serving the same probe with `--kv-offloading-backend lmcache
#     --kv-offloading-size 100` changes nothing: 5.98 ms and a 13.28 ms median.
#   * Async scheduling. Already fixed (this file's sweeps are synchronous), and it
#     accounts for the 4.5 -> 5.9 ms part of the low-batch gap.
# What is left is a ~20% step-cost residual with no identified cause yet, plus the
# operating-point feedback it drives. `examples/analysis/rollout_fit_vs_real_itl.py`
# prints the binned table.
#
# MEASUREMENT NOTE (2026-11-10). The `park`/`resume` request rows are now stamped
# at the turn's own completion and the tool's own fire time. Stamping them at the
# event loop's global clock used to report a 1.77 s median wait for a plan whose
# median is 1.00 s: the loop aligns the fleet to whichever instance ran furthest
# ahead, and that alignment delay was being folded into the replayed tool wait.
# The delay is real queueing, and it now shows where it happens, in the next
# turn's `dispatch_time`.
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
# The log directory mixes two traffic kinds that look identical in route_trace.log
# (both sample rollout_n=8 responses per prompt): the training rollout, whose
# request/prompt ids are small sequential integers, and the colocated validation
# batch, whose ids are snowflake-shaped. Measured from the log: training ran
# 14:33:59-14:46:12 UTC over prompt ids 0-63 (512 trajectories = two steps of
# 32 x 8), validation ran 14:50:04-14:56:43 UTC over 78 snowflake prompt ids.
# The extractor cannot separate them by sibling count the way the 4B run's
# 16-vs-8 split does, so the trace is ordered by first event and only the
# training groups are read. 64 is not a tuning knob: it is the number of prompt
# groups the two training steps consumed.
export TRAIN_GROUPS="${TRAIN_GROUPS:-64}"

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
# The engine's context limit, from the run's max_position_embeddings override.
# It is deliberately not MAX_PROMPT_LENGTH + MAX_OUTPUT_LENGTH: the real
# deployment accepts a 32768-token context built from tool output even though
# neither per-dimension cap allows it on its own.
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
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
export EXTRA_OVERRIDES="workload.trace.path=${TRACE} workload.trace.n_groups=${TRAIN_GROUPS} policy.staleness=${POLICY_STALENESS} telemetry.level=full job.max_model_len=${MAX_MODEL_LEN} rollout.max_concurrency=${MAX_CONCURRENCY} rollout.router.max_concurrent_seqs_per_instance=${ACTIVE_CAP} rollout.max_active_trajectories=${MAX_ACTIVE_TRAJECTORIES} ${EXTRA_OVERRIDES:-}"

bash "${SCRIPT_DIR}/simulate.sh"
