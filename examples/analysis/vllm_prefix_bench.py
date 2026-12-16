"""
Measure real vLLM prefill steps whose prompt cache covers part of the prompt.

Each case warms the prefix cache with `P` tokens, then alternates a cold batch of `B`
prompts of length `L` with a batch whose first `P` tokens are the warmed prefix and
whose last `C = L - P` tokens are new. vLLM schedules the cold step with `B * L`
context tokens and the hit step with `B * C`, so the server's own `Iteration(...)` log
pairs the measured `elapsed_ms` with the exact `(P, C)` split. A batched prompt list
can be admitted over more than one engine iteration, so consecutive iterations are
summed until they cover the batch.

The script runs on the GPU host, starts its own server, and writes JSON under
`outputs/analysis/`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

_ITERATION = re.compile(
    r"Iteration\((?P<index>\d+)\): "
    r"(?P<ctx_requests>\d+) context requests, "
    r"(?P<ctx_tokens>\d+) context tokens, "
    r"(?P<gen_requests>\d+) generation requests, "
    r"(?P<gen_tokens>\d+) generation tokens, "
    r"iteration elapsed time: (?P<elapsed_ms>[0-9.]+) ms"
)


def _request(port: int, model: str, prompts: list[list[int]], timeout: float = 600.0) -> dict:
    body = json.dumps(
        {
            "model": model,
            "prompt": prompts,
            "max_tokens": 1,
            "temperature": 0.0,
            "ignore_eos": True,
        }
    ).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _reset_cache(port: int) -> None:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/reset_prefix_cache", data=b"", method="POST"
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        response.read()


def _wait_ready(port: int, log: Path, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5):
                return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2.0)
    raise TimeoutError(f"Server not ready after {timeout}s. Tail:\n{log.read_text()[-4000:]}")


def _prefixes(length: int, block: int) -> list[int]:
    candidates = {length // 2, 3 * length // 4, length - 1024}
    out = sorted(
        p - p % block for p in candidates if 0 < p < length and (length - p) >= block
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ["MODEL_PATH"])
    parser.add_argument("--vllm-bin", default="vllm")
    parser.add_argument("--port", type=int, default=8137)
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192, 16384])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-num-batched-tokens", type=int, default=65536)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/analysis/vllm_prefix_bench.json")
    )
    parser.add_argument(
        "--log", type=Path, default=Path("outputs/analysis/vllm_prefix_bench_server.log")
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ, VLLM_SERVER_DEV_MODE="1")
    log_handle = args.log.open("w")
    server = subprocess.Popen(
        [
            args.vllm_bin,
            "serve",
            args.model,
            "--served-model-name",
            "probe",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            str(args.max_model_len),
            "--max-num-batched-tokens",
            str(args.max_num_batched_tokens),
            "--gpu-memory-utilization",
            "0.9",
            "--enable-prefix-caching",
            "--enable-logging-iteration-details",
            "--port",
            str(args.port),
        ],
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        env=env,
    )
    try:
        _wait_ready(args.port, args.log, timeout=900.0)
        rng = random.Random(20261103)
        cases = []
        for length in args.lengths:
            for prefix in _prefixes(length, args.block_size):
                for batch in args.batch_sizes:
                    if batch * length <= args.max_num_batched_tokens:
                        cases.append((length, prefix, batch))

        # Absorb first-request overhead before any measurement.
        _request(args.port, "probe", [[rng.randrange(1000, 140000) for _ in range(256)]])
        start_mark = args.log.stat().st_size

        plan = []
        for length, prefix, batch in cases:
            chunk = length - prefix
            _reset_cache(args.port)
            base = [rng.randrange(1000, 140000) for _ in range(length)]
            _request(args.port, "probe", [base[:prefix]])
            plan.append({"kind": "warm", "length": length, "prefix": prefix,
                         "chunk": prefix, "batch": 1})
            for repeat in range(args.repeats):
                cold = [
                    [150000 + repeat] + [
                        rng.randrange(1000, 140000) for _ in range(length - 1)
                    ]
                    for _ in range(batch)
                ]
                _request(args.port, "probe", cold)
                plan.append({"kind": "cold", "length": length, "prefix": 0,
                             "chunk": length, "batch": batch})
                hit = [
                    base[:prefix]
                    + [rng.randrange(1000, 140000) for _ in range(chunk)]
                    for _ in range(batch)
                ]
                _request(args.port, "probe", hit)
                plan.append({"kind": "hit", "length": length, "prefix": prefix,
                             "chunk": chunk, "batch": batch})
    finally:
        server.send_signal(signal.SIGTERM)
        try:
            server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            server.kill()
        log_handle.close()

    iterations = []
    measured_log = args.log.read_bytes()[start_mark:].decode(errors="ignore")
    for line in measured_log.splitlines():
        if "(dummy)" in line:
            continue
        match = _ITERATION.search(line)
        if match is not None and int(match["ctx_requests"]) > 0:
            iterations.append(
                {
                    "index": int(match["index"]),
                    "ctx_requests": int(match["ctx_requests"]),
                    "ctx_tokens": int(match["ctx_tokens"]),
                    "gen_requests": int(match["gen_requests"]),
                    "elapsed_ms": float(match["elapsed_ms"]),
                }
            )

    expected = [step["chunk"] * step["batch"] for step in plan]
    rows = []
    cursor = 0
    aligned = True
    # A batched HTTP prompt can be scheduled over more than one engine iteration (the
    # engine admits the prompts it has seen so far). Sum consecutive iterations until
    # they cover the batch.
    for step in plan:
        need_tokens = step["chunk"] * step["batch"]
        need_requests = step["batch"]
        tokens = requests = 0
        elapsed = 0.0
        while cursor < len(iterations) and (tokens < need_tokens or requests < need_requests):
            item = iterations[cursor]
            tokens += item["ctx_tokens"]
            requests += item["ctx_requests"]
            elapsed += item["elapsed_ms"]
            cursor += 1
            if tokens > need_tokens or requests > need_requests:
                aligned = False
                break
        if not aligned or tokens != need_tokens or requests != need_requests:
            aligned = False
            break
        rows.append(dict(step, elapsed_ms=elapsed))
    aligned = aligned and cursor == len(iterations)

    payload = {
        "aligned": aligned,
        "n_expected": len(plan),
        "n_iterations": len(iterations),
        "rows": rows,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps({k: payload[k] for k in ("aligned", "n_expected", "n_iterations")}))
    if not aligned:
        print("first 20 expected context tokens:", expected[:20])
        print("first 20 observed iterations:", iterations[:20])
    else:
        for length, prefix, batch in cases:
            cold = [r["elapsed_ms"] for r in rows
                    if r["kind"] == "cold" and r["length"] == length
                    and r["batch"] == batch]
            hit = [r["elapsed_ms"] for r in rows
                   if r["kind"] == "hit" and r["length"] == length
                   and r["prefix"] == prefix and r["batch"] == batch]
            if cold and hit:
                cold.sort()
                hit.sort()
                print(
                    f"L={length:6d} B={batch} P={prefix:6d} C={length - prefix:5d} "
                    f"cold={cold[len(cold) // 2]:8.2f}ms hit={hit[len(hit) // 2]:8.2f}ms "
                    f"ratio={hit[len(hit) // 2] / cold[len(cold) // 2]:.3f}"
                )


if __name__ == "__main__":
    main()
