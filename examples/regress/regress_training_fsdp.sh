#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
INPUT="${INPUT:-${ROOT_DIR}/outputs/profile/qwen3_8b/fsdp/profiles/fsdp.jsonl}"
OUTPUT="${OUTPUT:-${ROOT_DIR}/outputs/cost/qwen3_8b/training_fsdp.json}"

cd "${ROOT_DIR}"
srl-regress training \
    --latency-model fsdp --memory-model fsdp \
    --input "${INPUT}" \
    --output "${OUTPUT}"
