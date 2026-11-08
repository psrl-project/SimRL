# Report: session scheduler and cache-aware router on the SWE-gym aligned run

## 1. Question and change

Does `rollout.session_scheduler=thunder_agent` (hang/continue of agent sessions) or
`rollout.router.strategy=cache_aware_v1` improve span on the aligned SWE-gym agentic
simulation, against the control `passthrough` + `request_num_balance`?

Both switches are off by default and the control reproduces the pre-change behaviour exactly
(`session_scheduler: passthrough` never arms a tick; the router default is unchanged).

## 2. Session

- git head `22caa80`; `scripts/preflight.py` exits 0.
- Engine binary md5 `3ffebf31161299329473564fdbca24a7`, unchanged before and after the sweep.
- Uncommitted `srl/` changes are the change under test: `component/agent/{proxy,__init__}.py`,
  the new `component/agent/session/`, `component/rollout/router/strategies/cache_aware_v1.py`,
  `simulator/{simulator,config}.py`, `config/{schema.py,defaults/simulate.yaml}`, `cli/main.py`.
- Preflight warnings carried: `SIMRL_KV_CACHE` was unset for the first probe (set to
  `$HOME/.cache/srl/kv_capacity.json` thereafter), and the tree is dirty by construction.
- Every arm: `examples/simulate/swe_gym_aligned.sh` unchanged, 5 versions, 16 groups x 16,
  TP2 rollout on 4 instances, FSDP2 + Ulysses SP4 training, `max_active_trajectories=64`.
- Points scale the measured KV capacity (8166 pages x 528 tokens) by a multiplier, with the
  probe disabled and `rollout.block_size=528` so the capacity is exact.

## 3. Gated results

All arms: `versions_done == 5`, `consumed_groups == 80` (1280 responses), zero dropped, no
livelock, `tokens_per_group` drift within 0.01%. Runs are deterministic; no seed variance was
measured.

| point | control span (s) | thunder | cache_aware_v1 | both |
|---|---|---|---|---|
| kv1.00 (deployment) | 11367.4 | +0.00% | +0.64% | +0.64% |
| kv0.10 | 11344.4 | +0.00% | +1.41% | +1.41% |
| kv0.08 | 11385.3 | −0.18% | +1.52% | +0.38% |
| kv0.06 | 11721.9 | −1.96% | +1.82% | +0.47% |
| **geomean (4 points)** | | **−0.54%** | **+1.35%** | **+0.72%** |

Negative is faster. Session scheduler decisions actually taken (`hangs`): 0 / 0 / 44 / 876 for
thunder across the four points. KV pressure is real and measured: mean `kv_cache_usage` rises
0.039 -> 0.391 -> 0.502 -> 0.755, with peak 1.000 at the last two points.

**Conclusion: neither switch is a lever on this deployment.** ThunderAgent's trigger cannot fire
at the deployment's KV headroom (mean usage 3.9%), and where it does fire it buys at most 2%.
`cache_aware_v1` is mildly *negative*, and the ablation says why.

### Ablation: what inside `cache_aware_v1` acts

First pass, at kv1.00, with the default `enable_trajectory_sticky=true`:

| arm (kv1.00, deployment point) | span (s) | vs control |
|---|---|---|
| control (`request_num_balance`) | 11367.4 | — |
| `prefix_aware` (pre-existing) | 11367.4 | identical |
| `cache_aware_v1` as PSRL runs it | 11440.6 | +0.64% |
| `cache_aware_v1` with both gates off | 11367.4 | identical |

With sticky already on, `cache_aware_v1` changes no placement at all. That is not because prefix
reuse is irrelevant -- it is because sticky already supplies it. Turning sticky off shows what
the policy is actually worth (see the next table): it is a **substitute** for trajectory sticky,
not an addition to it.

### Trajectory sticky on/off, and whether cache routing substitutes for it

| arm | kv1.00 span | hit tokens | kv0.08 span | hit tokens |
|---|---|---|---|---|
| `enable_trajectory_sticky=true` (deployment) | 11367.4 | 596.1 M | 11385.3 | 582.5 M |
| sticky off | 11534.6 (+1.47%) | 508.3 M (−14.7%) | 12281.9 (+7.88%) | 270.4 M (−53.6%) |
| sticky off + `cache_aware_v1`, gates off | 11352.8 (−0.13%) | 596.1 M (+0.00%) | 11344.8 (−0.36%) | 591.8 M (+1.6%) |
| sticky on + `cache_aware_v1`, gates off | 11367.4 (identical) | 596.1 M | 11385.3 (identical) | 582.5 M |

- **Sticky does exactly what it is supposed to**: it skips 14.7% more prefill at the deployment's
  headroom and 53.6% more under KV pressure. Its span value is 1.5% and 7.9% respectively.
- **`cache_aware_v1` reproduces it exactly, and slightly exceeds it** at kv0.08 (+1.6% hit
  tokens). The user-facing claim "a KV-aware router ends up behaving like sticky" holds.
- **PSRL's admission gates blunt it.** At kv1.00, sticky off plus `cache_aware_v1` *with* gates
  recovers hits only to −4.0% of the sticky-on value (span +1.10%, versus −0.13% with the gates
  off). Both gates default on because that is what PSRL runs; on this workload they cost more
  than the routing rule gains, which is why the headline `cache_aware_v1` row above is slightly
  negative.

**Prefill is cheap relative to decode here.** 87.7 M extra prefill tokens at kv1.00 cost 167 s of
span, about 0.5 M tokens/s across four TP2 instances; 312 M at kv0.08 cost 897 s. That is why a
large change in prefill work moves span by single-digit percent.

## 4. Failed gates

None. Every point passed every gate. Two arms are byte-identical to their control, which G4
treats as "not wired"; both are explained, not dropped:

- `thunder` at kv1.00 and kv0.10: the scheduler ran (the counter is reported and the same
  scheduler fires 876 times at kv0.06), but its trigger — an instance over its KV reservation —
  was never met. Identical output is the correct answer, not a wiring failure.
- `prefix_aware` and ungated `cache_aware_v1`: the placement rule genuinely never prefers a
  different instance.

## 5. Not established

- **A confound in the simulator itself, not in the treatments.** `log_telemetry=false` does not
  only stop writing; it makes `RolloutComponent` batch engine iterations
  (`instance_stream_suppressed` -> `batches_iterations`). The same arms then differ by up to
  41% of span (control 16049.7 vs 11367.4 at kv1.00; `round_robin` 15332.0 vs 11341.0). The
  batching path documents itself as exact. Both sets of numbers cannot be right, and the
  difference is larger than either treatment's effect. All numbers above are the
  telemetry-on (deployment-default) mode; the batching mode is not reported as a speedup
  because it is the suspect one, but it is also unreconciled. **This must be resolved before
  any scheduling comparison in this repo is trusted.**
- KV pressure is created but does not move span much (+3.1% from 4% to 76% mean usage), so this
  harness cannot say what thunder would do on a genuinely KV-starved deployment. A run at
  kv0.03 does bind hard (control 27162 vs 11367, and the fleet preempts constantly), but the
  scheduler arm there was abandoned as intractable: under that much pressure almost every tick
  acts, every acting tick realigns the fleet, and one arm did not finish version 0 in 18
  minutes.
- One trace, one model, one TP. No seed variance (the simulator is deterministic).
- The validation traffic the real run spends 5,534 s on is still not simulated.

## 6. Simulation cost of the mechanism

An acting tick must roll back and realign the whole fleet before it can read every instance at
one instant. Measured on this workload, a tick that aligns and decides nothing costs about 12%
of span on its own. `SessionScheduler.peek_wants_tick` exists so that a tick which would decide
nothing never pays for the alignment; without it every scheduler run would carry that artifact.
Under pressure, when almost every tick acts, the arm is still several times the control's
wall-clock time (5 s cadence used here, ThunderAgent's own delta-t; PSRL defaults to 1 s, which
is 5x more alignments for a result within a percentage point).

## 7. Where the engine time goes, and why the prefill saving is small

The simulator now prints, at the end of every run, the engine time split and the prefill hit
rate. `StepStat.dt_prefill` is the marginal cost of that step's prefill: the same decode batch
priced with no prefill at all, subtracted from the step's charge. Both backends compute it and
agree; the sums are over committed step stats, so undo needs no extra bookkeeping.

**Two denominators, and they are not the span.** Within one step the split is exact: a
prefill-bearing step averages 240.6 ms at kv1.00 with sticky on, of which 231.7 ms (96.3%) is
prefill, and only 21,162 of 115,439 steps carry any prefill. Summed over the run, the engine
time is 25,652 s for a 11,307 s span, because four instances run in parallel and are 57% busy.
That sum was cross-checked against the occupancy stream, integrating the time each instance had
work: 25,675 s, a 0.09% disagreement. The printed shares are of engine time.

Five versions, telemetry on, `cache_aware_v1` with both admission gates off unless stated.

| point | arm | span | prefill s (share) | decode s (share) | hit rate | computed prefill |
|---|---|---|---|---|---|---|
| kv1.00 | sticky on | 11307.1 | 9491.8 (37.0%) | 16160.6 (63.0%) | 94.8% | 37.9 M |
| kv1.00 | sticky off | 11493.5 (+1.65%) | 12283.6 (43.7%) | 15851.7 | 80.7% | 142.1 M |
| kv1.00 | sticky off + v1, gates on | 11421.1 (+1.01%) | 11497.6 (41.7%) | 16087.5 | 90.5% | 69.8 M |
| kv1.00 | sticky off + v1, gates off | 11310.3 (+0.03%) | 9514.7 (37.1%) | 16099.4 | 94.8% | 38.0 M |
| kv0.08 | sticky on | 11312.6 | 9753.2 (37.6%) | 16199.1 (62.4%) | 93.6% | 47.4 M |
| kv0.08 | sticky off | 12234.5 (+8.15%) | 20105.0 (56.3%) | 15613.7 | 42.7% | 421.3 M |
| kv0.08 | sticky off + v1, gates on | 11573.3 (+2.30%) | 12879.1 (44.6%) | 15981.2 | 84.2% | 116.0 M |
| kv0.08 | sticky off + v1, gates off | 11311.8 (-0.01%) | 9618.8 (37.4%) | 16119.7 | 94.2% | 42.8 M |

Reading it:

- **Sticky is a prefill lever and nothing else.** Turning it off leaves decode time where it was
  (16.16 ks -> 15.85 ks, and 16.20 -> 15.61) and raises prefill 29% at kv1.00 and 106% at
  kv0.08. Computed prefill tokens go up 3.7x and 8.9x.
- **The KV-aware router reproduces it**: at both points, sticky off plus `cache_aware_v1` with
  the gates off lands within 3% of the sticky-on prefill time and 0.03% of its span.
- **PSRL's waiting-queue gate is the reason the stock configuration loses.** With it on, hit
  rate recovers only to 90.5% / 84.2%, and the span is 1.01% / 2.30% worse than sticky-on.
- **Why a 3.7x increase in computed prefill moves span by 1.65%**: prefill is 37% of engine
  time, engine time is spread over four instances in parallel, and the training steps occupy
  roughly 9.5 ks of the 11.3 ks span. Rollout is not the critical path here, so even doubling
  its prefill cost is partly absorbed by the overlap. This is the same reason the KV-pressure
  points move span so little.
