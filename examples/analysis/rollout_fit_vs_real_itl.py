"""Score a fitted rollout cost model against a real run's own engine stats.

The fit is only trustworthy where it was measured. This script asks the opposite
question from the profiler's own MRE: given the real deployment's request rates
and context depths, does the fitted decode step match the times that deployment
actually observed?

Input is the per-instance `stats_r*_dp0.jsonl` a PSRL/vLLM engine writes: one
row per poll with `num_running_reqs` and `avg_itl`. `avg_itl` is the effective
inter-token interval, so it is a *lower bound on nothing and an upper bound on a
pure decode step*: every request's token waits through any prefill that the same
scheduler iteration interleaved, and this agentic workload generates a median of
57 tokens per turn against a 13k-token context, so most of its iterations carry
prefill work. A ratio well below 1 therefore means "the deployment's decode
iterations are not pure", not "the fit is wrong". The simulator prices that
prefill separately, so the end-to-end check is the per-turn service time the
alignment run reports, not this table. The
context depth is not in those rows, so it is taken from the same run's
`route_trace.log` -- the median `prompt_tokens + response_tokens` at pop.

Usage:
    python examples/analysis/rollout_fit_vs_real_itl.py \
        --artifact outputs/cost/swe_agent_lm_7b/rollout_psrl_tp1.json \
        --log-dir <psrl log dir>
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from srl.cost.rollout.base import RolloutWorkload
from srl.cost.rollout.psrl import PSRLFitted

_POP = re.compile(r'event="pop"')
_FIELD = re.compile(r'(\w+)=("[^"]*"|\S+)')
_BINS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def _decode_context(log_dir: Path) -> tuple[float, float]:
    """Context depth a decode step actually sees, and the median for contrast.

    A decode step reads the context *at that step*, and a request spends most of
    a turn near its longest context, so the depth weighted by decoded tokens is
    the right one to price. The token-weighted median is not: on the 7B run the
    two differ by 27% (16,361 against 12,905 tokens), which is enough to make a
    correct model look 40% fast at high batch.
    """
    weighted = 0.0
    tokens = 0.0
    depths: list[float] = []
    for line in (log_dir / "route_trace.log").open(encoding="utf-8", errors="replace"):
        if not _POP.search(line):
            continue
        row = dict(_FIELD.findall(line))
        if "prompt_tokens" not in row:
            continue
        prompt = int(row["prompt_tokens"])
        generated = int(row.get("response_tokens", 0))
        if generated <= 0:
            continue
        mid = prompt + generated / 2.0
        weighted += generated * mid
        tokens += generated
        depths.append(mid)
    if not tokens:
        raise SystemExit(f"No completed turns in {log_dir / 'route_trace.log'}")
    return weighted / tokens, statistics.median(depths)


def _itl_by_running(log_dir: Path) -> tuple[dict[int, list[float]], float]:
    """Effective decode step seconds per running-request count, and the unit scale."""
    rows: dict[int, list[float]] = defaultdict(list)
    for path in sorted(glob.glob(str(log_dir / "stats_r*_dp0.jsonl"))):
        for line in Path(path).open(encoding="utf-8", errors="replace"):
            record = json.loads(line)
            running = int(record.get("num_running_reqs") or 0)
            itl = record.get("avg_itl")
            if running <= 0 or itl is None:
                continue
            rows[running].append(float(itl))
    if not rows:
        raise SystemExit(f"No avg_itl samples in {log_dir}/stats_r*_dp0.jsonl")
    probe = statistics.median([v for values in rows.values() for v in values])
    # vLLM writes seconds; older PSRL builds wrote milliseconds.
    scale = 1.0 if probe < 1.0 else 1e-3
    return rows, scale


def _bin_of(running: int) -> int:
    for edge in _BINS:
        if running <= edge:
            return edge
    return _BINS[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument(
        "--context",
        type=int,
        default=0,
        help="Context depth to price; 0 takes the run's own median from route_trace.log.",
    )
    args = parser.parse_args()

    artifact = json.loads(args.artifact.read_text())
    entry = artifact["entries"][0]
    coefficients = entry["coefficients"]
    model = PSRLFitted(
        prefill_other_b=coefficients["prefill_other_b"],
        prefill_attn_k=coefficients["prefill_attn_k"],
        prefill_other_k=coefficients["prefill_other_k"],
        decode_other_b=coefficients["decode_other_b"],
        decode_other_k=coefficients["decode_other_k"],
        decode_attn_k=coefficients["decode_attn_k"],
    )

    if args.context:
        context, median_context = float(args.context), float(args.context)
    else:
        context, median_context = _decode_context(args.log_dir)
    rows, scale = _itl_by_running(args.log_dir)

    print(f"artifact    {args.artifact}")
    print(f"log dir     {args.log_dir}")
    print(
        f"context     {context:.0f} tokens (token-weighted decode depth; "
        f"median pop total is {median_context:.0f})"
    )
    print()
    print(f"{'running':>8} {'n':>7} {'real ms':>10} {'model ms':>10} {'ratio':>7}")
    # Only bins this deployment actually populated; a bin with no samples says
    # nothing and an empty row would read as a match.
    for edge in _BINS:
        samples = [
            (r, v * scale) for r, values in rows.items() if _bin_of(r) == edge for v in values
        ]
        if not samples:
            continue
        # Price every sample at its own running count and take the median of the
        # predictions. The decode component is linear in the count, so this equals
        # pricing the bin's median count; doing it per sample keeps that true if
        # the form ever stops being linear.
        real = statistics.median([value for _, value in samples])
        predicted = statistics.median(
            [
                model.predict(
                    RolloutWorkload(
                        phase="decode", n_tokens=r, sum_l2=0.0, ctxsum=r * context, request_count=r
                    )
                )
                for r, _ in samples
            ]
        )
        print(
            f"{edge:>8} {len(samples):>7} {real * 1e3:>10.2f} "
            f"{predicted * 1e3:>10.2f} {predicted / real:>7.3f}"
        )


if __name__ == "__main__":
    main()
