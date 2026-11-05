#!/usr/bin/env bash
# Render the real PSRL SWE-gym run and its simulation side by side.
#
# Three figures per side, drawn by the same code: `instance_load` (occupancy),
# and `agentic_timeline` (trajectories parked on a tool call vs running). The
# real side is converted once — `srl-psrl-plot` writes the converted store under
# outputs/visualize/, and every figure is then re-rendered from that store, so a
# second look costs no re-conversion.
#
# The layout flags are not defaults: this run's log directory was reused across
# three runs, so the rollout engines and the real training ranks have to be named
# explicitly. See examples/simulate/swe_gym_aligned.sh for the full story.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

PSRL_LOG_DIR="${PSRL_LOG_DIR:-/apdcephfs_zwfy10_303541817/share_303541817/lhy/psrl/examples/mini_swe/fsdp_psrl_log/GRPO-Qwen3.5-4B-swe_gym-fsdp2-staleness_1}"
RUN_NAME="${RUN_NAME:-$(basename "${PSRL_LOG_DIR}")}"
SIM_RUN_DIR="${SIM_RUN_DIR:-${ROOT_DIR}/outputs/simulate/swe_gym_aligned}"
REAL_DIR="${REAL_DIR:-${ROOT_DIR}/outputs/visualize/${RUN_NAME}}"
INSTANCES="${INSTANCES:-0,1,2,3}"
TRAIN_WORKER_GLOB="${TRAIN_WORKER_GLOB:-TrainWorker_R[0-7].log}"
UTC_OFFSET_HOURS="${UTC_OFFSET_HOURS:-8}"
TIME_LABEL="${TIME_LABEL:-Wall-clock Time (s)}"

if [[ ! -d "${PSRL_LOG_DIR}" ]]; then
    echo "Missing PSRL log directory: ${PSRL_LOG_DIR}" >&2
    exit 1
fi
if [[ ! -d "${SIM_RUN_DIR}/logs" ]]; then
    echo "Missing simulation logs: ${SIM_RUN_DIR}/logs" >&2
    echo "Simulate first: bash examples/simulate/swe_gym_aligned.sh" >&2
    exit 1
fi

# --- real side: one conversion, then every figure from its store -------------
python -m srl.cli.psrl_plot "${PSRL_LOG_DIR}" \
    --output-dir "${REAL_DIR}" \
    --instances "${INSTANCES}" \
    --train-worker-glob "${TRAIN_WORKER_GLOB}" \
    --utc-offset-hours "${UTC_OFFSET_HOURS}" \
    --include-agentic-turns \
    --only instance_load \
    --time-label "${TIME_LABEL}"

python -m srl.cli.plot "${REAL_DIR}" \
    --only agentic_timeline \
    --time-label "${TIME_LABEL}"

# --- simulated side: same two figures, same labels ---------------------------
python -m srl.cli.plot "${SIM_RUN_DIR}" --only instance_load --time-label "${TIME_LABEL}"
python -m srl.cli.plot "${SIM_RUN_DIR}" --only agentic_timeline --time-label "${TIME_LABEL}"

cp "${REAL_DIR}/plots/instance_load.png" "${SCRIPT_DIR}/instance_load_${RUN_NAME}.png"
cp "${REAL_DIR}/plots/agentic_timeline.png" "${SCRIPT_DIR}/agentic_timeline_${RUN_NAME}.png"
cp "${SIM_RUN_DIR}/plots/instance_load.png" "${SCRIPT_DIR}/instance_load_simulated_swe_gym.png"
cp "${SIM_RUN_DIR}/plots/agentic_timeline.png" "${SCRIPT_DIR}/agentic_timeline_simulated_swe_gym.png"

echo "Figures copied beside this script:"
echo "  instance_load_${RUN_NAME}.png / agentic_timeline_${RUN_NAME}.png  (real)"
echo "  instance_load_simulated_swe_gym.png / agentic_timeline_simulated_swe_gym.png  (simulated)"
