# Prefill attention pricing: the `work` tier

Date: 2026-11-03

## Problem

`ComposedRollout` prices a step's prefill attention by folding the whole prefilling set
into one context-attention lookup:

```
seq_len      = sum_l2 / (prefill_ctx or n_tokens)
prefill_reqs = (prefill_ctx or n_tokens)^2 / sum_l2
```

The fold charges two things it should not.

1. `extent = prefilled + chunk`, so `T(extent)` prices a full causal triangle over every
   key, including prefix-cache hits that were never computed. On the Qwen3-8B/H20 TP1
   table, a 2000-token chunk over a 14000-token prefix is priced at 483.2 ms all-layer
   against 117.6 ms of real attention work.
2. The weighted-mean length is below the work-preserving length whenever prompts differ,
   because attention work is convex in length.

Both shapes are ordinary in RL rollout: GRPO group sampling shares a prompt prefix,
preemption resumes with one, and agentic turns reuse context.

## Design

Add `rollout_cost.prefill_attention: fold | work`, default `fold`.

`fold` keeps today's reduction and must stay byte-identical. `work` reduces the
prefilling set to two moments:

```
work_i = chunk_i * (prefix_i + chunk_i / 2)
W      = sum(work_i)
B      = number of prefilling requests in the step
L      = max(int(round(sqrt(2 * W / B))), 1)
```

and makes one `context` query at `batch_size=B, seq_len=L`. `L` is the uniform length
whose triangle over `B` requests carries the same work as the real batch.

Properties:

- No prefix and equal lengths: `W = B*L^2/2`, so `L` is the original length and the
  query, and therefore the result, is identical to `fold`.
- With a prefix, `W` counts only the chunk rows attending over the prefix plus
  themselves, so the cached triangle disappears.
- Unequal lengths become the root-mean-square length, preserving convex work.
- The real prefill batch size is kept. Pricing each request separately at `batch_size=1`
  discards batch parallelism and lands below the work formula in mixed-prefix batches.

The `_attention_key` tuple stays `(seq_len, prefill_reqs)`, so the C++ `AttentionKey`
struct, its hash, and both memo maps keep their shape. Only the derivation branches on
the mode.

Fallbacks for callers that reconstruct a workload from aggregate traces and cannot know
chunks or prefixes:

- `prefill_work == 0` while `sum_l2 > 0` means assume no prefix: `W = sum_l2 / 2`.
- `prefill_reqs == 0` means derive the count from the moments, exactly as `fold` does.

The engines always supply exact values.

### Engine accumulation

Every prefill accumulation site adds

```
prefill_work += chunk * (prefix + chunk / 2)
```

where `prefix` is the request's token count after any prefix-cache hit and before the
chunk. `prefill_reqs` is the existing prefill-request counter. The accumulation is
unconditional, so the Python engine, its non-mutating estimate twin, the C++ engine and
the forecast replay stay in lockstep without a mode-dependent branch.

## Scope

In scope: `RolloutWorkload`, `ComposedRollout`, the config schema and defaults, the
Python engine, the C++ engine and its Python trampoline, the forecast drain, the kernel
validation CLI, tests and docs.

Out of scope: the `profiled` tier. It needs a new two-axis `(chunk, prefix)` kernel
measurement, a mixed-batch correction and GPU time, and will get its own spec.

Known limit: a single query preserves total work but not the length distribution. One
long chunk beside many short ones is priced as a uniform batch. `fold` has the same
class of error, so `work` is no worse, but the skew term needs the deferred
`profiled` measurements.

## Verification

- `fold` is byte-identical: memoised equals uncached, and the C++ term fast path equals
  `predict`, both compared with `==`.
- Unit invariants: equal-length no-prefix equals `fold`; a longer prefix at fixed chunk
  lowers the attention term; mixed lengths match a hand-computed `sqrt(2W/B)` query.
- Python and C++ hand the cost model identical moments for the same state.
- The existing kernel baseline assumes prefix 0 when it reconstructs steps, so it can
  regression-check `work` but cannot demonstrate the prefix fix. That evidence needs a
  per-request scheduler capture, which is a separate change.
