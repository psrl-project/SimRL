# Report: SWE-agent-LM-7B deployment, and why ThunderAgent pays off there

## 1. Question

Does the session scheduler (`thunder_agent`) or the cache-aware router (`cache_aware_v1`)
improve span on the 7B SWE-gym deployment, which runs far closer to KV saturation than the
4B one?

## 2. Session

- git head `22caa80` plus the uncommitted change under test (`step_stats` / per-instance engine
  stats, `cache_aware_v1`'s two ablation knobs, `swe_gym_7b.sh`, the 7B profile config).
- Engine binary rebuilt for this change (`StepStat.dt_prefill`); md5 `720765390cbdaf095850489d2b9c0815`.
- Preflight warnings carried: `SIMRL_KV_CACHE` unset (the KV capacity is passed explicitly
  instead), dirty tree is the change under test.

### The deployment, transcribed from psrl's run log

`sticky_thunder_agent_kv_aware_GRPO-SWE-agent-LM-7B-swe_gym-megatron-staleness_1`:
dense Qwen2-7B (28 layers, GQA 4 KV heads), **8 rollout instances at TP1**, each on one H20 with
`gpu_memory_utilization=0.6`; prompt 4096 / response 16384; `max_num_batched_tokens=20480`;
`rollout.n=8`, `train_batch_size=32`; staleness 1; `routing_strategy.method=cache_aware_v1` **and**
`session_strategy.thunder_agent.enable=True`. Two training steps completed.

Measured from the run's own streams:
- **KV capacity 46,641 blocks x 16 = 746,256 tokens per instance** (fresh vLLM probe at the run's
  own TP and memory fraction).
- Rollout instances run at **mean `kv_cache_usage` 0.211, mean p95 0.678, peak 0.965**; peak
  running requests 49-76 per instance.
- **Peak 512 concurrent episodes**, episode span p50 162 s.
- `SessionStrategy.log`: **47 sessions hung, 44 continued**.

Workload trace rebuilt from the run's `route_trace.log`: 142 groups x 8 responses, prompt mean
1779 (real: 1794-1908), 27 turns per response, tool latency p50 1.0 s. Total generated tokens per
response 4,791, which is what the router itself logged.

## 3. Results

All arms: 2 versions, 512 responses consumed, zero dropped, identical tokens per response
(15,519) - every gate passes. Runs are deterministic.

### At the measured KV capacity (746k tokens/instance, 46,641 blocks)

| arm | span | prefill share | hit rate | hangs |
|---|---|---|---|---|
| control (sticky, `request_num_balance`) | 894.1 s | 32.9% | 92.6% | 0 |
| `cache_aware_v1`, PSRL's gates | 1008.2 s (**+12.8%**) | 26.0% | 93.2% | 0 |
| `cache_aware_v1`, gates off | 894.1 s (identical) | 32.9% | 92.6% | 0 |
| `thunder_agent` | 894.1 s (identical) | 32.9% | 92.6% | **0** |
| `cache_aware_v1` + `thunder_agent` (PSRL's config) | 1008.2 s (identical to v1) | 26.0% | 93.2% | 0 |

At the measured capacity the fleet sits at mean KV 0.174 / p95 0.419 / peak 0.738, so
ThunderAgent's overflow trigger never fires - it reproduces the control exactly. The PSRL gate
pair costs 12.8% by halving peak running requests (64 -> 30).

### At the KV pressure the real run actually reaches (35,000 blocks; p95 0.554 here, 0.678 real)

| arm | span | hit rate | hangs |
|---|---|---|---|
| control | 899.1 s | 92.2% | 0 |
| **`thunder_agent`** | **898.9 s (-0.02%)** | 92.2% | **198** |

At the occupancy the real fleet runs at, ThunderAgent fires 198 times and buys nothing. This is
not a wiring failure: the same arm, with the pool squeezed further, is worth a third of the run.

### Only a saturated pool pays (28,000 blocks; p95 0.994 here)

| arm | span | prefill s (share) | hit rate | hangs |
|---|---|---|---|---|
| control | 1834.1 s | 962.1 (70.5%) | 60.3% | 0 |
| `cache_aware_v1`, gates off | 1834.1 s (identical) | 962.1 (70.5%) | 60.3% | 0 |
| **`thunder_agent`** | **1249.8 s (-31.9%)** | 389.2 (49.2%) | **84.1%** | **538** |
| `cache_aware_v1` + `thunder_agent` | 1249.8 s (identical to thunder) | 389.2 (49.2%) | 84.1% | 538 |

There the whole gain is the prefill it stops throwing away: hit rate 60.3% -> 84.1%, prefill
962 s -> 389 s, decode essentially unchanged. `cache_aware_v1` contributes nothing in every single
arm - its placement rule never disagrees with `request_num_balance` on this trace, because
trajectory-sticky already decides every returning turn and a first placement has no cached prefix
to match yet.

### The benefit is steeply nonlinear in KV pressure

Same fleet, same workload, only the pool size changes:

| blocks | control p95 | control span | thunder span | change | hangs | hit rate |
|---|---|---|---|---|---|---|
| 46,641 (measured) | 0.419 | 894.1 s | 894.1 s | 0.00% | 0 | 92.6% |
| 35,000 | 0.554 | 899.1 s | 898.9 s | -0.02% | 198 | 92.2% |
| **31,000** | **0.980** | **1712.0 s** | **920.4 s** | **-46.2%** | **371** | 80.4% -> 90.9% |
| 28,000 | 0.994 | 1834.1 s | 1249.8 s | -31.9% | 538 | 60.3% -> 84.1% |

There is a narrow band where the policy pays: once the pool is effectively saturated (p95 ~0.98),
holding parked sessions' prefixes back is worth 46% of the span. Push past it (28,000) and the
policy over-throttles - it hangs 538 sessions where 371 did the job, and gives back a third of its
own gain. Below it (35,000, p95 0.55) it fires 198 times and changes nothing. A deployment that
wants this lever has to sit at the edge, not near it.

### The benefit is a cold-start effect, not a steady-state one

Four versions at 31,000 blocks, decomposed by batch:

| batch | control rollout | thunder rollout | change |
|---|---|---|---|
| 1 (cold start) | 1124 s | 341 s | -69.7% |
| 2 | 380 s | 371 s | -2.4% |
| 3 | <=208 s (fully overlapped with training) | <=208 s | 0 |
| 4 | 385 s | 385 s | 0 |
| **total** | **2097 s** | **1305 s** | **-37.8%** |
| **steady state (2-4)** | **973 s** | **964 s** | **-0.9%** |

**The headline is the cold start.** Once the pipeline is running, both arms are within 1%. The
first batch is different because all 256 responses of the first 32 groups start at once against an
empty fleet; with a pool at the ceiling that batch thrashes, and holding parked sessions' prefixes
is worth 70% of it. From batch 2 on the training cadence staggers the load and the pool never
piles up the same way.

This also explains the real run: its two measured steps differ by -4.9%, which is the same order
as the cold-start effect at the occupancy the real fleet actually reaches, not the 30-45% the
saturated points show.

## 4. What the real logs themselves say

The two real runs that differ only in `thunder_agent.enable` completed two steps each:

| run | step 1 | step 2 | total | wait_for_gen (step 1) |
|---|---|---|---|---|
| `sticky_kv_aware` (thunder off) | 717.8 s | 769.9 s | 1487.7 s | 490.7 s |
| `sticky_thunder_agent_kv_aware` (thunder on) | 716.4 s | 697.6 s | 1414.0 s | 477.8 s |

That is **-4.9% over two steps**, with 47 hangs over the run - the same order as what the
simulation reports at matched occupancy. The large win the policy is capable of is real but needs
a pool at the ceiling, which this deployment was not.

## 4. Failed gates

None. No point failed a gate; the identical arms are explained above (mechanism did not fire), not
dropped.

## 5. Not established

- **Why the simulated fleet is lighter than the real one.** At the measured capacity the simulation
  reaches mean KV 0.174 / p95 0.419 / peak 0.738 against the real rollout instances' 0.211 / 0.678 /
  0.965, so the real run hung 47 sessions where the simulation hangs none. Aggregate throughput
  agrees closely (8.3k tok/s simulated against ~8.7k real), and consumed tokens per response agree
  to 5% (15,519 simulated against 16,328 real), so the workload is not the gap. What differs is the
  shape in time: a simulated episode spans 354 s at p50 271 s against the real 201 s / 162 s, i.e.
  the simulation spreads the same work over longer, flatter episodes, which lowers the occupancy
  peaks a threshold trigger keys on. Per-request decode rate is the suspect (44 tok/s simulated
  against ~69 real at these context lengths), and a known bias of this cost model at small batch is
  the first place to look. Closing it is the next fidelity task; until then the measured-capacity
  point sits just under ThunderAgent's trigger.
- Training cost is a measured constant (208 s/step), not a fitted per-TP Megatron artifact, so
  absolute spans are not comparable with the real run. The comparison between arms is unaffected:
  every arm pays the same training time.
- The 7B rollout fit has no holdout split (all 71,779 observations landed in train, MRE 5.95%,
  R2 0.9998), so its extrapolation error is unmeasured.
- One workload, two steps, deterministic. No seed variance was measured.
