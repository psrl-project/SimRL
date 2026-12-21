#!/usr/bin/env bash
# Measure how much context a real deployment of Qwen3.5-9B can hold.
#
# Why this exists: on this hybrid model (8 full-attention layers, 24
# linear-attention) the engine's "GPU KV cache size" line is a concurrency-derived
# figure, and `num_gpu_blocks * block_size` is not the context capacity either.
# One usage block covers many context tokens. The only honest source is the
# usage gauge itself, read while requests of known length are resident.
#
# What it does: starts vLLM with the deployment's engine args, sends requests of
# several known token lengths, reads `vllm:kv_cache_usage_perc` at peak and
# `vllm:cache_config_info`, then fits
#
#     blocks(C) = C / tokens_per_block + intercept
#
# and writes {num_gpu_blocks, block_size, tokens_per_block, capacity_tokens}.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0,1 bash examples/profile/kv/kv_capacity.sh \
#       outputs/probe/qwen35_9b/kv_capacity.json
#
# It needs two free GPUs and about five minutes, most of it engine startup.
set -euo pipefail

OUT="${1:-outputs/probe/qwen35_9b/kv_capacity.json}"
MODEL="${MODEL_PATH:-${MODEL_PATH:-}}"
if [[ -z "${MODEL}" ]]; then
    echo "MODEL_PATH is required (HuggingFace checkpoint dir)." >&2
    exit 2
fi
PORT="${PORT:-8199}"
TP="${TP:-2}"
GPUS="${CUDA_VISIBLE_DEVICES:-0,1}"

mkdir -p "$(dirname "$OUT")"

setsid env CUDA_VISIBLE_DEVICES="$GPUS" vllm serve "$MODEL" \
    --dtype bfloat16 --load_format dummy --distributed_executor_backend mp \
    --max_model_len 262144 --max_num_seqs 256 --enable_chunked_prefill \
    --max_num_batched_tokens 16384 --enable_prefix_caching \
    --logprobs_mode processed_logprobs --gpu_memory_utilization 0.8 \
    --tensor_parallel_size "$TP" --seed 42 --scheduling_policy fcfs \
    --compilation_config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}' \
    --port "$PORT" --host 0.0.0.0 > /tmp/kv_capacity_serve.log 2>&1 &
SERVER_PID=$!
# setsid makes the server its own process-group leader, so the cleanup can take
# the EngineCore and workers down with it; a SIGTERM to the API process alone
# leaves them holding the GPUs.
trap 'kill -KILL -- -"$SERVER_PID" 2>/dev/null || true' EXIT

echo "waiting for the engine on port ${PORT}..."
for _ in $(seq 1 480); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then break; fi
    sleep 5
done
if ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "engine did not become healthy; see /tmp/kv_capacity_serve.log" >&2
    exit 1
fi

python3 - "$PORT" "$MODEL" "$OUT" <<'PY'
import json
import random
import re
import sys
import threading
import time
import urllib.request

port, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = f"http://127.0.0.1:{port}"


def metrics():
    text = urllib.request.urlopen(BASE + "/metrics", timeout=10).read().decode()
    usage = None
    config = None
    for line in text.splitlines():
        if line.startswith("vllm:kv_cache_usage_perc"):
            usage = float(line.rsplit(" ", 1)[1])
        elif line.startswith("vllm:cache_config_info"):
            config = dict(re.findall(r'(\w+)="([^"]*)"', line))
    return usage, config


def generate(length):
    random.seed(length)
    prompt = [random.randrange(1000, 140000) for _ in range(length)]
    body = json.dumps(
        {"model": model, "prompt": prompt, "max_tokens": 4, "min_tokens": 4,
         "temperature": 0.0, "ignore_eos": True}
    ).encode()
    request = urllib.request.Request(
        BASE + "/v1/completions", data=body, headers={"Content-Type": "application/json"}
    )
    urllib.request.urlopen(request, timeout=1800).read()


def measure(length):
    peak = [0.0]
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            try:
                usage, _ = metrics()
                if usage is not None:
                    peak[0] = max(peak[0], usage)
            except Exception:
                pass
            time.sleep(0.02)

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    generate(length)
    time.sleep(0.3)
    stop.set()
    thread.join()
    return peak[0]


_, config = metrics()
if not config or "num_gpu_blocks" not in config:
    sys.exit("vllm:cache_config_info is missing; cannot read the pool geometry")
num_blocks = int(config["num_gpu_blocks"])
block_size = int(config["block_size"])

status = config.get("num_gpu_blocks_override", "None")
print(f"engine: num_gpu_blocks={num_blocks} block_size={block_size} override={status}")

lengths = [20000, 50000, 100000, 150000]
samples = []
for length in lengths:
    peak = measure(length)
    blocks = peak * num_blocks
    samples.append({"tokens": length, "peak_usage": peak, "blocks": blocks})
    print(f"  C={length:>7}  peak_usage={peak:.6f}  blocks={blocks:.1f}")

# Least squares for blocks = C / tokens_per_block + intercept.
n = len(samples)
sx = sum(s["tokens"] for s in samples)
sy = sum(s["blocks"] for s in samples)
sxx = sum(s["tokens"] ** 2 for s in samples)
sxy = sum(s["tokens"] * s["blocks"] for s in samples)
slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
intercept = (sy - slope * sx) / n
tokens_per_block = 1.0 / slope
capacity = num_blocks * tokens_per_block

result = {
    "model": model,
    "num_gpu_blocks": num_blocks,
    "block_size": block_size,
    "tokens_per_block": tokens_per_block,
    "intercept_blocks": intercept,
    "capacity_tokens": capacity,
    "mamba_cache_mode": config.get("mamba_cache_mode", "unknown"),
    "enable_prefix_caching": config.get("enable_prefix_caching", "unknown"),
    "samples": samples,
    "method": "peak vllm:kv_cache_usage_perc against a request of known length",
}
with open(out, "w") as handle:
    json.dump(result, handle, indent=2, sort_keys=True)
print(
    f"tokens_per_block={tokens_per_block:.1f}  "
    f"capacity={capacity:,.0f} tokens  -> {out}"
)
PY
