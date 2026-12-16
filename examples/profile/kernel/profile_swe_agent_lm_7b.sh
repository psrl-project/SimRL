#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TP="${TP:-1}"
CONFIG="${CONFIG:-${ROOT_DIR}/examples/profile/kernel/swe_agent_lm_7b_h20_tp${TP}.yaml}"
# Restricts `run` to one kernel family, e.g. to re-sweep attention without spending time on
# GEMM. The deployment is TP=1, so there is no collective family to sweep.
FAMILY="${FAMILY:-all}"
ACTION="${1:-all}"

case "${ACTION}" in
    run)
        srl-profile kernels run --config "${CONFIG}" --family "${FAMILY}"
        ;;
    verify-shapes)
        srl-profile kernels verify-shapes --config "${CONFIG}"
        ;;
    fit-floor)
        srl-profile kernels fit-floor --config "${CONFIG}"
        ;;
    holdout)
        srl-profile kernels holdout --config "${CONFIG}" --fraction 1.0
        ;;
    all)
        srl-profile kernels run --config "${CONFIG}" --family "${FAMILY}"
        srl-profile kernels fit-floor --config "${CONFIG}"
        srl-profile kernels holdout --config "${CONFIG}" --fraction 1.0
        ;;
    *)
        echo "Usage: $0 [run|verify-shapes|fit-floor|holdout|all]" >&2
        echo "  TP=1             selects examples/profile/kernel/swe_agent_lm_7b_h20_tp\${TP}.yaml" >&2
        echo "  FAMILY=attention restricts run to one family" >&2
        exit 1
        ;;
esac
