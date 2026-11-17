#!/usr/bin/env bash
# Sweep every preset. psrl and verl_v1 lead, because they are the contrast the
# study is built around: a bound that waits against a bound that discards.
#
# Presets run in sequence while their own points run in parallel, so one
# preset's failure does not hide eleven others. Each preset's exit status is
# reported at the end.
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

PRESETS=(
    psrl
    verl_v1
    verl_v1_wait
    verl
    areal
    roll
    slime_l1
    slime_flush
    skyrl
    openrlhf
    dressage
    nemo_rl
    nemo_rl_in_order
    nemo_rl_ready_first
    nemo_rl_weight_fifo
    trl
    prime_rl
    prime_rl_lag
    stacked_l1
    stacked_l1_l2
    stacked_l1_l3
    stacked_l1_l2_l3
)

declare -A status
for preset in "${PRESETS[@]}"; do
    echo ""
    echo "================ ${preset} ================"
    if bash "${SCRIPT_DIR}/sweep.sh" "${preset}"; then
        status["${preset}"]=ok
    else
        status["${preset}"]=FAILED
    fi
done

echo ""
echo "================ summary ================"
failed=0
for preset in "${PRESETS[@]}"; do
    printf '  %-10s %s\n' "${preset}" "${status[${preset}]}"
    [[ "${status[${preset}]}" == "ok" ]] || failed=1
done
exit "${failed}"
