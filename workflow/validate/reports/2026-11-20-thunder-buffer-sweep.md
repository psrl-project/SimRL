# ThunderAgent-original `buffer_per_session` sweep on the 9B SWE-Gym deployment

Detailed implementation analysis, full mechanism tables and the optimization list are in
`notes/thunder-buffer-sweep.zh-CN.md`. This file is the short validate-format record.

## 1. Question and change

Does ThunderAgent-original's fixed per-session KV reservation (`BUFFER_PER_PROGRAM = 100` in the
upstream implementation, `rollout.session_scheduler_args.buffer_per_session` in SimRL) improve the
9B SWE-Gym agentic run when it is tuned, on a workload that is already KV-saturated?

Control: `buffer_per_session=100` (the upstream default). Treatment: the same scheduler and router
(`thunder_agent_original` + `thunder_agent_original`), only the buffer changed. Point: batch 64,
10 versions, no engine concurrency cap (`rollout.max_concurrency=null`,
`max_active_trajectories=0`), KV pool 4,159,472 tokens per instance, trace
`keepctx10_20261112_141654`.

## 2. Session

- git head `0874997`; no `srl/` files modified. Every row in the gated table below records that
  head. The last fine/peak runs (1280, 1408, 4608, 5632, 7168, 7680, 9216, 16384) record
  `2b25b96`, which another session committed during the sweep; they are G5 failures and are dropped.
- `workflow/validate/scripts/preflight.py` blocks on this host because the conda env's editable
  install maps `srl` to `/tmp/simrl-breakpoint-s2/srl`. The sweep ran through
  `examples/simulate/sky_swe_9b.sh`, which prepends the main checkout to `PYTHONPATH`; the imported
  `srl` was verified to be `/apdcephfs_zwfy/share_303760348/lhy/SimRL/srl`. This is a same-tree,
  same-head comparison, not a fingerprinted run. A strict G5 run runs every arm in one dev
  workspace through `workspace run`, so each row records the same `code.fingerprint`.
- `SIMRL_KV_CACHE` is unset; the runs pass the measured
  `outputs/probe/qwen35_9b/kv_capacity.json` via `KV_PROBE_FILE`, so no run re-probes.
- Deterministic workload: re-running `B=100` reproduces the earlier
  `sky_sweep_nocap/b64_thunder` span (57,607.05 vs 57,607.048 s). No seed variance was measured.

## 3. Gated results (G3-passing points)

| point | control span (s) | treatment span (s) | speedup | consumed_groups | tokens/group drift | treatment concurrency |
|---|---:|---:|---:|---:|---:|---:|
| B=0 | 57,607 | 61,728 | 0.933× | 640 | +0.56% | 288.4 |
| B=32 | 57,607 | 59,534 | 0.968× | 640 | +0.65% | 283.9 |
| B=128 | 57,607 | 62,752 | 0.918× | 640 | -0.27% | 253.3 |
| B=256 | 57,607 | 54,069 | 1.065× | 640 | +0.95% | 285.2 |
| B=512 | 57,607 | 54,115 | 1.064× | 640 | +0.54% | 275.1 |
| B=768 | 57,607 | 50,974 | 1.130× | 640 | +0.78% | 271.1 |
| B=1024 | 57,607 | 47,557 | 1.211× | 640 | +0.43% | 266.7 |
| B=1536 | 57,607 | 40,411 | 1.426× | 640 | +0.00% | 262.6 |
| B=2048 | 57,607 | 36,544 | 1.576× | 640 | -0.32% | 240.2 |
| **B=3072** | **57,607** | **32,185** | **1.790×** | **640** | **+0.27%** | **240.3** |

No geometric mean is quoted: the grid is a tuning grid, and the headline is the best gated point,
not an average over the grid. The gated optimum is `B=3072`: span -44.1%, hit rate 47.8% → 92.0%,
prefill 33,082 → 6,371 s, computed prefill tokens 2.10B → 331M, preemption events 2,429 → 50,
mean concurrency 274.2 → 240.3.

## 4. Failed gates

| point | gate | observed | threshold |
|---|---|---|---|
| B=64 | G3 tokens/group | +1.32% | >1% |
| B=4096 | G3 tokens/group | +1.09% | >1% |
| B=5120 | G3 tokens/group | +1.45% | >1% |
| B=6144 | G3 tokens/group | +1.62% | >1% |
| B=8192 | G3 tokens/group | +2.05% | >1% |
| B=12288 | G3 tokens/group | +2.07% | >1% |

Among these, the 4096–12288 points are directionally faster (span 29.8–30.8k, hit rate 93%+);
B=64 is only -0.9% and is dropped for mix drift. None of the G3-failing points is counted as a
speedup. A controlled re-run with a fixed consumed set is the next step.

**G5 failures (different code commit).** The last runs landed after another session committed
`2b25b96` in the main checkout: `B=1280`, `B=1408`, `B=4608`, `B=5632`, `B=7168`, `B=7680`,
`B=9216`, `B=16384` all record `commit=2b25b96`, while the control and the gated table above record
`0874997`. They are dropped from every comparison even where their G3 drift is under 1% (notably
`B=5632`, +0.38%); a same-commit re-run is required before they can be reported.

## 5. Not established

- Real vLLM deployment behaviour; this is the simulator.
- b16/b32, `max_concurrency=256`, and other traces. The buffer's optimum is workload-tail-driven.
- The per-session predictor, priority-order fix, and KV-watermark controller proposed in the notes;
  they were not implemented or measured.
- No same-commit point above `B=12288`; `B=16384` finished on `2b25b96` (31,248 s) and is
  G5-dropped. The upper edge of the plateau is therefore inferred from 12288 plus the (invalid)
  16384 direction, not from a gated point.

## 6. Follow-up: joint `(B, tick, env_token_weight)` sweep and priority ablation

The joint sweep ran in a pinned worktree (`/tmp/simrl_joint`, commit `38d7e24` + the srl patch;
its five srl files are byte-identical to `3aba823`) with the performance-optimal continue mode
`legacy + filter_pending_hung=False`. It found a better gated point than the 5 s-only grid:

| point | span (s) | vs same-tick B=100 | hit rate | tokens/group drift | preemptions |
|---|---:|---:|---:|---:|---:|
| `B=8192, tick=10000, w=1.0` | **29,787** | **1.945×** | 94.2% | +0.60% | 0 |
| `B=12288, tick=10000, w=1.0` | 29,841 | 1.942× | 94.7% | +0.92% | 0 |
| `B=4096, tick=1000, w=1.0` | 30,692 | 1.871× | 92.0% | +0.36% | 0 |

`B=12288, tick=2000, w=0.6` is 30,271 (2.019× against its slow control) but its absolute span is
worse than 29,787; the best absolute point is the 8192/10 s row. The split phase's best gated point
is `B_gen=3072, B_env=6144` at 31,792 (+0.63%, 1.812×); `B_gen=3072, B_env=4096` is 30,570 but
fails G3 (+1.36%). The split is a ~1% improvement over single `B=3072`, not over 8192/10 s.

At 5 s, `B=8192` fails G3 (+2.05%); at 10 s its control mix changes and it passes (+0.60%).
**The tick and the buffer must be reported jointly; a 5 s-only sweep misses the 1.94× point.**
`w=1.0` is the only weight that passes G3 at the peak; lower weights look similar in span but
their same-weight control is shorter, so their drift exceeds 1%.

The 8-arm continue ablation at `B=3072`/5 s/`w=1.0` (all on `de507cf`):

| priority | continue_on_miss | filter_pending_hung | span (s) |
|---|---|---:|---:|
| legacy | false | false | **32,184.8** |
| legacy | true | false | **32,184.6** |
| legacy | false/true | true | 33,498.1 (+4.08%) |
| upstream | true/false | false | 33,061–33,396 (+2.7–3.8%) |
| upstream | true | true | 33,359.7 (+3.65%) |

So the upstream continue order is faithful but 2.7–4.1% slower here, and the pending-hung filter
is the largest single regression: the no-op continue was acting as a capacity reservation for
sessions whose tools had not returned. The performance path should use
`continue_priority="legacy"` and `filter_pending_hung=False`; the upstream mode stays as a
fidelity option. The `B_gen/B_env` split is implemented, but `B_gen=128/B_env=3072` behaves like
`B=100`, not `B=3072`: `active_running` is dominated by `STATUS_GENERATE`, so `B_gen` must carry
the global admission slack.
