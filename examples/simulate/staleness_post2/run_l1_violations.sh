#!/usr/bin/env bash
# Part III-1: does an L1-only bound hold per training batch, or only on average?
#
# Three frameworks whose only staleness control is an admission count, each at
# its tightest non-degenerate setting, run long enough for the trace's response
# tail to outlive several training versions. The figure these feed plots one
# stacked bar per training batch, so a batch that carries a trajectory above
# the knob's value is visible individually rather than averaged away.
#
# N_VERSIONS is deliberately far above the sweep's own: staleness cannot exceed
# the number of versions a run contains, so a short run reports its own length
# instead of the mechanism. It is therefore set here unconditionally, from
# VERSIONS, because the regime file a caller sources first exports its own
# N_VERSIONS and a `:-` default would quietly defer to it.
#
# The regime (batch, mesh, trace) is the one the staleness_throughput sweeps
# run in, and the nemo_rl point carries that sweep's pins, so a point here is
# the same configuration as the sweep's knob-1 point, only longer.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
RUNS="${RUNS:-${ROOT_DIR}/outputs/simulate/staleness_post2/l1_violations}"

export SIMRL_BACKEND="${SIMRL_BACKEND:-cpp}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export GROUP_SIZE="${GROUP_SIZE:-8}"
export N_VERSIONS="${VERSIONS:-50}"
export MAX_OUTPUT_LENGTH="${MAX_OUTPUT_LENGTH:-38912}"
export TRACE="${TRACE:-${ROOT_DIR}/outputs/workload/qwen3_8b_dapo_38912_tp1/joint.jsonl}"
export N_INSTANCES="${N_INSTANCES:-2}"
export ROLLOUT_TP="${ROLLOUT_TP:-1}"
export TRAINING_TP="${TRAINING_TP:-2}"
export TRAINING_PP="${TRAINING_PP:-3}"
export TRAINING_DP="${TRAINING_DP:-1}"

# name|policy|overrides -- each framework's tightest setting that still admits ahead.
# ready_first at knob 1 never admits ahead of the batch being trained, so it is
# a synchronous run; knob 2 is its tightest setting that does, and is run as
# its own point alongside rather than instead.
POINTS=(
    "areal|areal|policy.max_head_offpolicyness=1"
    "skyrl|skyrl|policy.max_staleness_steps=1"
    "nemo_rl_ready_first|nemo_rl|policy.sampler=ready_first policy.max_staleness_versions=1 policy.max_inflight_prompts=$((BATCH_SIZE * 6)) policy.max_buffered_rollouts=$((BATCH_SIZE * 6))"
    "nemo_rl_ready_first_k2|nemo_rl|policy.sampler=ready_first policy.max_staleness_versions=2 policy.max_inflight_prompts=$((BATCH_SIZE * 6)) policy.max_buffered_rollouts=$((BATCH_SIZE * 6))"
)

for point in "${POINTS[@]}"; do
    IFS='|' read -r name policy overrides <<< "${point}"
    run_dir="${RUNS}/${name}"
    mkdir -p "${run_dir}"
    echo "[run] ${name}  (${overrides})"
    (
        export OUTPUT_DIR="${run_dir}"
        export POLICY="${policy}"
        export EXTRA_OVERRIDES="${overrides} telemetry.exclude=[instance,rollout_step]"
        bash "${ROOT_DIR}/examples/simulate/psrl_aligned.sh" > "${run_dir}/run.out" 2>&1
    )
    rm -rf "${run_dir}/logs/instance" "${run_dir}/logs/rollout_step.jsonl"
    grep -E "Simulation complete|livelock" "${run_dir}/run.out" || true
done
