#!/usr/bin/env bash
# Part III-4: every framework's effective throughput at equal achieved staleness.
#
# A framework's knob is not its achieved staleness. verl's own span formula is
# v_train - admit_version + 1, NeMo-RL's in_order stamps a target step and lands
# one under its knob, and an L1-only quota can overshoot its knob entirely. So
# this sweeps each framework's knob, reads the achieved maximum staleness back
# out of the finished run, and keeps the point that hit the target, rather than
# trusting a per-framework offset table to stay correct.
#
# A framework that cannot reach a target bound on this trace has no point at it.
# That is a property of the mechanism, not a gap in the data.
#
# Every control here is a MATCHED_* variable. The regime file a caller sources
# before pinning exports BATCH_SIZE, GROUP_SIZE, N_VERSIONS, MAX_OUTPUT_LENGTH
# and TRACE, so a `${BATCH_SIZE:-16}` default would quietly defer to it. The
# values this run uses are assigned to those names unconditionally, from the
# MATCHED_* names, and printed before anything runs.
#
# MATCHED_CAP selects the response cap and the trace recorded at it:
#   38912  the post's own cap; outside the training fit's domain on four features
#   10240  inside that domain; the robustness arm
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"

MATCHED_CAP="${MATCHED_CAP:-38912}"
MATCHED_BOUNDS="${MATCHED_BOUNDS:-1 2 3}"
MATCHED_CANDIDATES="${MATCHED_CANDIDATES:-1 2 3 4 5 6}"
MATCHED_BATCH="${MATCHED_BATCH:-16}"
MATCHED_GROUP="${MATCHED_GROUP:-8}"
MATCHED_VERSIONS="${MATCHED_VERSIONS:-10}"
MATCHED_PARALLEL="${MATCHED_PARALLEL:-12}"
# true skips a point whose request stream exists. Only valid within one pinned
# commit: a reused point from another commit would mix code versions.
MATCHED_REUSE="${MATCHED_REUSE:-false}"
# Optional space-separated policy names to run. Empty runs every framework.
# A restricted run writes a restricted manifest; run once more with
# MATCHED_REUSE=true and an empty value to rebuild the full one.
MATCHED_ONLY="${MATCHED_ONLY:-}"

case "${MATCHED_CAP}" in
    38912) MATCHED_TRACE_DEFAULT="${ROOT_DIR}/outputs/workload/qwen3_8b_dapo_38912_tp1/joint.jsonl" ;;
    10240) MATCHED_TRACE_DEFAULT="${ROOT_DIR}/outputs/workload/qwen3_8b_dapo_tp1/joint.jsonl" ;;
    *) echo "MATCHED_CAP must be 38912 or 10240, got '${MATCHED_CAP}'" >&2; exit 1 ;;
esac
MATCHED_TRACE="${MATCHED_TRACE:-${MATCHED_TRACE_DEFAULT}}"
RUNS="${MATCHED_RUNS:-${ROOT_DIR}/outputs/simulate/staleness_post2/matched_${MATCHED_CAP}}"

export SIMRL_BACKEND=cpp
export CUDA_VISIBLE_DEVICES=0
export BATCH_SIZE="${MATCHED_BATCH}"
export GROUP_SIZE="${MATCHED_GROUP}"
export N_VERSIONS="${MATCHED_VERSIONS}"
export MAX_OUTPUT_LENGTH="${MATCHED_CAP}"
export TRACE="${MATCHED_TRACE}"
export N_INSTANCES=2
export ROLLOUT_TP=1
export TRAINING_TP=2
export TRAINING_PP=3
export TRAINING_DP=1

[[ -f "${TRACE}" ]] || { echo "Missing trace ${TRACE}" >&2; exit 1; }

echo "== resolved regime =="
echo "  cap=${MAX_OUTPUT_LENGTH} trace=${TRACE}"
echo "  batch=${BATCH_SIZE} group=${GROUP_SIZE} versions=${N_VERSIONS} instances=${N_INSTANCES}"
echo "  rollout_tp=${ROLLOUT_TP} training=tp${TRAINING_TP}/pp${TRAINING_PP}/dp${TRAINING_DP} backend=${SIMRL_BACKEND}"
echo "  bounds=(${MATCHED_BOUNDS}) candidates=(${MATCHED_CANDIDATES}) parallel=${MATCHED_PARALLEL} reuse=${MATCHED_REUSE}"
echo "  runs=${RUNS}"

POOL_PIN="policy.max_inflight_prompts=$((BATCH_SIZE * 6)) policy.max_buffered_rollouts=$((BATCH_SIZE * 6))"

# label|policy|knob|extra pins -- the pins are the ones the staleness_throughput
# grid for the same framework carries, so a point here is that grid's point.
FRAMEWORKS=(
    "verl (drop)|verl_v1|policy.max_off_policy_threshold|policy.num_warmup_batches=1 policy.max_off_policy_strategy=drop"
    "verl (wait)|verl_v1|policy.max_off_policy_threshold|policy.num_warmup_batches=1 policy.max_off_policy_strategy=wait"
    "TRL|trl|policy.max_staleness|"
    "AReaL|areal|policy.max_head_offpolicyness|"
    "SkyRL|skyrl|policy.max_staleness_steps|"
    "OpenRLHF|openrlhf|policy.async_queue_size|policy.partial_rollout_enable=true"
    "slime|slime|policy.group_prefetch_factor|policy.server_concurrency=$((BATCH_SIZE * GROUP_SIZE / N_INSTANCES)) policy.flush_cache_interval=1"
    "ROLL|roll|policy.async_generation_ratio|"
    "prime-rl|prime_rl|policy.max_off_policy_steps|"
    "Dressage|dressage|policy.keep_versions|"
    "NeMo-RL (windowed)|nemo_rl|policy.max_staleness_versions|policy.sampler=windowed ${POOL_PIN}"
    "NeMo-RL (in_order)|nemo_rl|policy.max_lookahead_versions|policy.sampler=in_order ${POOL_PIN}"
    "NeMo-RL (ready_first)|nemo_rl|policy.max_staleness_versions|policy.sampler=ready_first ${POOL_PIN}"
    "NeMo-RL (weight_fifo)|nemo_rl|policy.max_staleness_versions|policy.sampler=weight_fifo ${POOL_PIN}"
)

mkdir -p "${RUNS}"

run_dir_of () {  # $1=label $2=policy $3=candidate
    echo "${RUNS}/${2}_$(echo "$1" | tr -cd '[:alnum:]')/k${3}"
}

run_point () {  # $1=run_dir $2=policy $3=overrides
    local run_dir="$1" policy="$2" overrides="$3"
    mkdir -p "${run_dir}"
    (
        export OUTPUT_DIR="${run_dir}"
        export POLICY="${policy}"
        export EXTRA_OVERRIDES="${overrides} telemetry.exclude=[instance,rollout_step]"
        bash "${ROOT_DIR}/examples/simulate/psrl_aligned.sh" > "${run_dir}/run.out" 2>&1
    ) || echo "  [fail] ${run_dir}"
    rm -rf "${run_dir}/logs/instance" "${run_dir}/logs/rollout_step.jsonl"
}

for entry in "${FRAMEWORKS[@]}"; do
    IFS='|' read -r label policy knob pins <<< "${entry}"
    if [[ -n "${MATCHED_ONLY}" && " ${MATCHED_ONLY} " != *" ${policy} "* ]]; then
        continue
    fi
    for candidate in ${MATCHED_CANDIDATES}; do
        run_dir="$(run_dir_of "${label}" "${policy}" "${candidate}")"
        if [[ "${MATCHED_REUSE}" == "true" && -f "${run_dir}/logs/request.jsonl" ]]; then
            continue
        fi
        while (( $(jobs -rp | wc -l) >= MATCHED_PARALLEL )); do wait -n || true; done
        echo "  [run] ${label} ${knob}=${candidate}"
        run_point "${run_dir}" "${policy}" "${knob}=${candidate} ${pins}" &
    done
done
wait

MANIFEST="${RUNS}/matched.tsv"
: > "${MANIFEST}"
for entry in "${FRAMEWORKS[@]}"; do
    IFS='|' read -r label policy knob pins <<< "${entry}"
    if [[ -n "${MATCHED_ONLY}" && " ${MATCHED_ONLY} " != *" ${policy} "* ]]; then
        continue
    fi
    for candidate in ${MATCHED_CANDIDATES}; do
        run_dir="$(run_dir_of "${label}" "${policy}" "${candidate}")"
        read -r achieved versions < <(python - "${run_dir}" <<'PY'
import sys
from pathlib import Path
from srl.diagnosis.staleness import staleness_breakdown
from srl.telemetry.store import JsonlStore
try:
    bd = staleness_breakdown(JsonlStore(Path(sys.argv[1]) / "logs"))
    print(bd.max_staleness, bd.n_versions)
except Exception:
    print(-1, -1)
PY
)
        printf '%s\t%s\t%s\t%s\t%s\n' "${label}" "${achieved}" "${candidate}" "${versions}" "${run_dir}" >> "${MANIFEST}"
        echo "  ${label}  ${knob}=${candidate}  ->  achieved=${achieved} versions=${versions}"
    done
done

echo ""
echo "== matched points per target bound (versions == ${N_VERSIONS}) =="
for bound in ${MATCHED_BOUNDS}; do
    echo "-- bound ${bound} --"
    awk -F'\t' -v b="${bound}" -v v="${N_VERSIONS}" \
        '$2==b && $4==v {printf "  %-22s knob=%-3s %s\n", $1, $3, $5}' "${MANIFEST}"
done
