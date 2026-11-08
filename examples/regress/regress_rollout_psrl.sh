#!/usr/bin/env bash
# NOTE (2026-11-07): the default INPUT below currently holds decode and mixed
# rows only -- its prefill rows were overwritten by a later, unrelated
# collect run that reused the same output path. PSRL needs at least five
# prefill observations and will refuse to fit until the sweep is re-run
# (`examples/profile/vllm/profile_qwen3_8b.sh all` for the prefill phase,
# then `srl-profile vllm collect`). The previously-committed
# outputs/cost/qwen3_8b/rollout_psrl.json was deleted for the same reason: it
# predates this script's current coefficient schema and cannot be reloaded.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
INPUT="${INPUT:-${ROOT_DIR}/outputs/profile/qwen3_8b/vllm_tp1/profiles/vllm.jsonl}"
OUTPUT="${OUTPUT:-${ROOT_DIR}/outputs/cost/qwen3_8b/rollout_psrl.json}"

cd "${ROOT_DIR}"
srl-regress rollout \
    --model psrl \
    --input "${INPUT}" \
    --output "${OUTPUT}"
