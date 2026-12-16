# Colocate vs disaggregate on the Qwen3.5-9B SkyRL-293 SWE-Gym workload at one 16-GPU budget

> **Correction (2026-11-24, later the same day).** The first verl grid ran
> `max_off_policy_threshold=1`. Verl's window is the inclusive admission span
> `span = v_train - admit_version + 1`, so threshold 1 admits only staleness 0. The requested
> staleness 1 is verl's threshold 2. Every verl number below was re-run at threshold 2 on
> `28.49.198.250`; the threshold-1 rows are withdrawn and are not quoted anywhere. The PSRL rows
> were unaffected: its preset takes a true staleness directly.

## 1. Question and change

At the same total of 16 GPUs, does sharing all of them between rollout and training (colocate) beat
splitting them (disaggregate)? Both arms run the real 9B SWE agentic trace, 10 versions, effective
staleness 1, and a `batch_size` sweep of 16, 32 and 64. The main grid uses the deployment's
`verl_v1` policy with `drop` (`max_off_policy_threshold=2`, which is effective staleness 1);
Section 9 adds the same six points under `PSRLPolicy` for a four-way comparison.

Colocate requires `n_instances x rollout TP == training tp*pp*dp*cp`, so the deployment's own shape
(8 rollout GPUs + 16 training GPUs = 24) cannot be compared directly. Both arms were rebuilt at 16
GPUs:

| arm | rollout | training | overlap | total |
|---|---|---|---|---|
| disaggregate | 4 instances x TP2 = 8 GPUs | TP2/PP1/CP2 -> DP2 = 8 GPUs | yes | 16 |
| colocate | 8 instances x TP2 = 16 GPUs | TP2/PP1/CP2 -> DP4 = 16 GPUs | no, GPUs are handed over | 16 |

Everything else is identical: the same trace, the same KV pool per TP2 instance (261,875 blocks of
16 tokens), sync 2.5s, `weight_load_time=0` for both arms, `num_warmup_batches=2.0`,
`request_num_balance` routing, `passthrough` sessions, trajectory sticky off, C++ backend. The
colocate handover is 5.0s each way, an assumption (Section 7 is its sensitivity check).

## 2. Session

- Workspace `workflow/_shared/workspaces/colocate-vs-disagg`, created from root at git head
  `5f92d5e` (root moved from `43283ea` to `5f92d5e` by another session before the workspace was
  made, which is why the sweep was pinned to the workspace).
- `preflight.py` in the workspace: `blocking: []`, `dirty_srl_files: []`, `srl` imported from the
  workspace tree, warning only `SIMRL_KV_CACHE is unset` (this driver sets `kv_blocks` explicitly,
  so nothing probes KV capacity).
- All twelve rows carry code fingerprint `b41d7084e89f`. The corrected verl rows carry driver
  digest `d7851df0951d` and were run on `28.49.198.250` (384 cores, load roughly 12 to 42); the
  psrl rows carry `10b5c3e8e6b4` and ran on the main host. `same_code` and `same_driver` pass
  within each sweep.
- Telemetry level `standard` on every point, not `off`, so both the load figures and the four-arm
  table use one logging policy. Six independent points ran in six processes
  (`parallel.run_grid`, `--workers 6`).

## 3. Results

Spans are simulated seconds for the whole job (10 versions). `tokens/s` is
`consumed_tokens / span`.

| batch | arm | span (s) | span vs disagg | tokens/s | tokens/s vs disagg | tokens/group | drift vs disagg | groups | dropped | train mean (s) | offline (s) | interrupted | mean KV (fleet sum) | mean fleet running |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | disaggregate | 14,473.3 | 1.000x | 3,508.3 | 1.000x | 317,356 | +0.00% | 160 | 1,216 | 597.0 | 0.0 | 0 | 1.13 | 292.2 |
| 16 | colocate | 12,512.7 | 1.157x | 4,022.5 | 1.147x | 314,577 | -0.88% | 160 | 1,216 | 310.4 | 3,103.7 | 1,896 | 1.01 | 242.3 |
| 32 | disaggregate | 29,643.5 | 1.000x | 3,484.5 | 1.000x | 322,789 | +0.00% | 320 | 2,480 | 1,215.0 | 0.0 | 0 | 2.30 | 628.7 |
| 32 | colocate | 23,999.0 | 1.235x | 4,306.9 | 1.236x | 323,004 | +0.07% | 320 | 2,368 | 622.0 | 6,219.6 | 3,769 | 1.95 | 466.8 |
| 64 | disaggregate | 89,912.6 | 1.000x | 2,243.5 | 1.000x | 315,191 | +0.00% | 640 | 4,704 | 2,365.3 | 0.0 | 0 | 3.72 | 914.6 |
| 64 | colocate | 49,790.0 | 1.806x | 4,085.0 | 1.821x | 317,801 | +0.83% | 640 | 4,944 | 1,206.1 | 12,061.0 | 7,668 | 4.07 | 995.0 |

Every row: `versions_done=10`, `livelocked=False`, `max_staleness=1`, `staleness_strict=True`.
The consumed staleness is 1 in both arms, as intended: with `drop` at threshold 2, a group may be
consumed one version after it was admitted, and none older survives.

## 4. Gates

| point | run_completed | consumed_groups | treatment_differs | tokens_per_group (1%) |
|---|---|---|---|---|
| b16 / colocate | pass | pass (160) | pass | **pass, ratio 0.9912** |
| b32 / colocate | pass | pass (320) | pass | **pass, ratio 1.0007** |
| b64 / colocate | pass | pass (640) | pass | **pass, ratio 1.0083** |

`same_code` and `same_driver` pass over all six rows, and the geometric mean of the gated speedup is
**1.372x** over three points. At the corrected threshold the consumed-work drift is under 1% at
every point, so the colocate ratios above are gate-clean speedups, not measurement comparisons.

The threshold-1 grid this report originally carried had 8% to 11% drift and failed this gate at
every point. That was a symptom of the too-strict threshold, not a property of the placement: with
threshold 1 almost every long group was dropped and replaced, and the two arms replaced different
groups.

## 5. Mechanism

1. **The rollout fleet, not the trainer, is the binding resource.** Disaggregate gives rollout half
   the GPUs, so the same demand lands on half the instances. Per-instance KV (fleet sum over the
   instance count) reaches about 0.58 at b32 and 0.93 at b64 in the disaggregate arm, while colocate
   stays at 0.24 and 0.51. That is why disaggregate throughput falls with batch
   (3,508 -> 3,485 -> 2,244 tokens/s) while colocate's stays flat (4,023 -> 4,307 -> 4,085).
2. **The wider trainer compounds it.** DP4 against DP2 makes the mean training step 1.93x, 1.95x
   and 1.96x shorter at b16, b32 and b64.
3. **The no-overlap penalty is roughly constant and does not dominate.** Colocate's offline windows
   total 24.8%, 25.9% and 24.2% of span. With a non-wasteful threshold, rollout is short enough
   that training is a quarter of the colocated job, but losing that overlap still costs less than
   doubling the rollout fleet gains.
4. **The advantage grows with batch** because the disaggregated fleet saturates first: span ratio
   1.16x -> 1.24x -> 1.81x, throughput ratio 1.15x -> 1.24x -> 1.82x. At b64 the half-fleet is close
   to KV-pegged, so going from 4 to 8 instances speeds rollout by more than the linear 2x.

## 6. Instance-load figures

Per point, `outputs/simulate/colocate_vs_disagg_9b_verl_s1/<point>/plots/instance_load.png`. The
colocate figures are titled "Instance Load, colocated" and cover every instance row with the
training block, because the instance holds no GPU for that span.

The four-arm comparison figure is `outputs/simulate/colocate_vs_disagg_9b/four_arms.png`; the
per-policy fleet-load grid is `outputs/simulate/colocate_vs_disagg_9b_verl_s1/fleet_load.png`.

## 7. Handover sensitivity

Re-run at the corrected threshold on `28.49.198.250`: the colocate b16 point at 1.0s, 5.0s (the
sweep's value) and 15.0s per handover, everything else identical
(`outputs/simulate/verl_s1_handover_{1s,15s}/`):

| handover each way | span (s) | train mean (s) | tokens/group | interrupted |
|---:|---:|---:|---:|---:|
| 1.0s | 12,432.7 | 302.37 | 314,577.4 | 1,896 |
| 5.0s (used) | 12,512.7 | 310.37 | 314,577.4 | 1,896 |
| 15.0s | 12,712.7 | 330.37 | 314,577.4 | 1,896 |

The span moves by exactly `2 x 10 x delta` (14s x 20 = 280.0s from 1s to 15s), and the token mix
and interruption count do not move at all. The handover is a pure additive shift on this workload,
with no feedback into the drop or scheduling decisions. At the assumed 5s it is 100s, or 0.80% of
span; even at 15s it is 2.36%. No conclusion above depends on the value.

## 8. Simulator cost of the colocate path

The corrected sweep's wall times (the remote host ran all six points concurrently; wall per point
therefore includes shared-host contention and must not be read as pure simulator cost):

| batch | disagg wall (s) | coloc wall (s) | wall vs disagg | disagg Mtoken | coloc Mtoken | disagg us/token | coloc us/token | per-token cost |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 343 | 469 | +36.7% | 50.8 | 50.3 | 6.75 | 9.32 | +38% |
| 32 | 727 | 999 | +37.4% | 103.3 | 103.4 | 7.04 | 9.66 | +37% |
| 64 | 1,941 | 2,351 | +21.1% | 201.7 | 203.4 | 9.62 | 11.56 | +20% |

The raw wall-per-simulated-second ratio is larger (the colocate arm serves about 1.8x more tokens
per simulated second at b64), but per unit of work the overhead is 20% to 38% in this concurrent
sweep.

**Logging A/B, same point, same host, run concurrently** (`outputs/simulate/ab_exclude_{off,on}/`):
the colocate b16 point at standard level, once with every stream and once with
`exclude=("rollout_step",)`. Span, tokens, `tokens_per_group` and interruptions were identical
(12,512.7s, 50.33M tokens, 314,577.4, 1,896), so the simulation did not change. Wall time went from
483s to 415s, **14.1% less**, and the logs shrank from 253MB to 124MB. Dropping `rollout_step` is
therefore a free 14% wall saving for a sweep that does not read the per-step stream.

**Phase attribution at the corrected threshold** (`profile_b64.py`, batch 64, two versions, run
alone on `28.49.198.250` so no sweep contention; seconds per million consumed tokens, which is
microseconds per token; `off` writes no telemetry, `standard` matches the sweep):

| phase | disagg off | coloc off | ratio | disagg std | coloc std | ratio |
|---|---:|---:|---:|---:|---:|---:|
| wall | 7.04 | 9.64 | +36.9% | 13.06 | 14.30 | +9.5% |
| `RolloutComponent.speculate` | 3.38 | 4.79 | +42% | 5.11 | 5.61 | +10% |
| `Simulator._seed_events` | 2.66 | 4.36 | +64% | 3.84 | 5.16 | +34% |
| `_rollback_rollout_fleet_and_align` | 1.55 | 2.45 | +58% | 2.25 | 3.00 | +33% |
| `_dispatch_router` | 1.35 | 1.56 | +16% | 2.25 | 2.47 | +10% |
| `_rollback_rollout_fleet` | 0.92 | 1.37 | +49% | 1.09 | 1.56 | +43% |
| `RolloutComponent.rollback` | 0.91 | 1.35 | +48% | 1.08 | 1.54 | +43% |
| `_take_fleet_offline` | 0 | 0.03 | n/a | 0 | 0.03 | n/a |

Per call, the fleet-wide operations grow with the instance count while the per-instance engine
step does not:

| phase | disagg off (ms) | coloc off (ms) | ratio | disagg std (ms) | coloc std (ms) | ratio |
|---|---:|---:|---:|---:|---:|---:|
| `_seed_events` | 1.310 | 2.294 | +75% | 1.893 | 2.714 | +43% |
| `_rollback_rollout_fleet_and_align` | 0.762 | 1.287 | +69% | 1.109 | 1.579 | +42% |
| `RolloutComponent.speculate` | 0.274 | 0.278 | +1% | 0.379 | 0.325 | -14% |
| `_dispatch_router` | 0.662 | 0.821 | +24% | 1.106 | 1.302 | +18% |

What this says:

1. **The colocate-specific interrupt is not the cost.** `_take_fleet_offline` is 0.03 us/token.
2. **With telemetry off, colocate costs 37% more per token**, and the increase sits in the
   fleet-wide per-event machinery (`_seed_events`, `_rollback_rollout_fleet_and_align`), whose
   per-call cost grows 69% to 75% from four to eight instances. A per-instance engine step
   (`.speculate`) is unchanged per call. The extra work is linear in fleet size.
3. **Under standard telemetry the gap shrinks to 9.5%**, because logging is 46.1% of disagg wall and
   32.6% of colocate wall, and its per-token cost does not scale with the instance count at b64.
   The logging cost per token is 6.0us for disagg and 4.7us for colocate.

The same fleet-size mechanism is why the six-way concurrent sweep shows a larger per-token gap
(20% to 38%): contention adds to both arms but the colocate points have more instances and more
events.

**Optimization space, ranked by pay:**

- **Telemetry is the largest measured lever.** The same-point A/B above shows a 14.1% wall saving
  from `exclude=("rollout_step",)` with an identical simulation, and the logger was 36% to 46% of
  wall in the isolated threshold-1 profile. A sweep that needs load figures can use that exclusion:
  it drops the per-step stream without changing which instances batch their iterations
  (`workflow/validate/reference/telemetry-exclude.md`).
- **Incremental seeding and rollback is a larger change than it looks**, and the sound design
  (split `speculate` into prediction and application) is analysed in
  `notes/design/incremental-undo.md`. Expected gain is 10% to 15% of off-mode wall.

## 9. PSRL arms and the four-way span comparison

The same six points were run with `PSRLPolicy` (reserve/occupy/consume) at true staleness 1, the
same trace, KV pool, meshes and batches. PSRL has no warmup knob; its startup admission is
`(staleness + 1) * batch_size`, so 32 groups at b16. Output root
`outputs/simulate/colocate_vs_disagg_9b_psrl/`, driver `--policy psrl`.

PSRL is gate-clean: `dropped=0` on every point, so both arms consume exactly the same groups and
`tokens_per_group` is identical (ratio 1.0000). All gates pass at all three points, and the
colocate speedup is 1.216x / 1.150x / 1.272x (geometric mean 1.211x).

| batch | policy | placement | span (s) | colocate speedup | tokens/s | consumed Mtoken | groups | dropped | train mean (s) | offline share |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | verl | disaggregate | 14,473.3 | 1.000x | 3,508.3 | 50.8 | 160 | 1,216 | 597.0 | 0.0% |
| 16 | verl | colocate | 12,512.7 | 1.157x | 4,022.5 | 50.3 | 160 | 1,216 | 310.4 | 24.8% |
| 16 | psrl | disaggregate | 13,154.8 | 1.000x | 4,593.0 | 60.4 | 160 | 0 | 724.6 | 0.0% |
| 16 | psrl | colocate | 10,819.3 | 1.216x | 5,584.5 | 60.4 | 160 | 0 | 377.2 | 34.9% |
| 32 | verl | disaggregate | 29,643.5 | 1.000x | 3,484.5 | 103.3 | 320 | 2,480 | 1,215.0 | 0.0% |
| 32 | verl | colocate | 23,999.0 | 1.235x | 4,306.9 | 103.4 | 320 | 2,368 | 622.0 | 25.9% |
| 32 | psrl | disaggregate | 22,005.6 | 1.000x | 5,338.9 | 117.5 | 320 | 0 | 1,400.4 | 0.0% |
| 32 | psrl | colocate | 19,138.1 | 1.150x | 6,138.9 | 117.5 | 320 | 0 | 715.7 | 37.4% |
| 64 | verl | disaggregate | 89,912.6 | 1.000x | 2,243.5 | 201.7 | 640 | 4,704 | 2,365.3 | 0.0% |
| 64 | verl | colocate | 49,790.0 | 1.806x | 4,085.0 | 203.4 | 640 | 4,944 | 1,206.1 | 24.2% |
| 64 | psrl | disaggregate | 48,442.0 | 1.000x | 4,872.4 | 236.0 | 640 | 0 | 2,807.9 | 0.0% |
| 64 | psrl | colocate | 38,090.0 | 1.272x | 6,196.6 | 236.0 | 640 | 0 | 1,419.5 | 37.3% |

| policy | b16 | b32 | b64 |
|---|---:|---:|---:|
| verl | 1.16x | 1.24x | 1.81x |
| psrl | 1.22x | 1.15x | 1.27x |

Figure: `outputs/simulate/colocate_vs_disagg_9b/four_arms.png` (left: absolute span, log scale;
right: the within-policy colocate advantage).

Three things stand out:

1. **Colocate wins under both policies at every batch**, at the deployment's admission window. The
   sign of the result does not depend on the staleness policy.
2. **At the deployment window PSRL is faster in absolute span at every point, but that is the
   window, not the policy.** Subject to the correction above: at warmup=2 verl is 89,913s against
   PSRL's 48,442s for b64 disaggregate and 49,790s against 38,090s for b64 colocate. Section 10
   shows that at the same two-batch admission window the two policies are within 4% to 6% of each
   other in both directions.
3. **The colocate ratios in this section are measured at warmup=2**, which keeps a third batch in
   flight and pushes the disaggregate half-fleet to 0.93 KV per instance at b64. Section 10 shows
   how much of that is the window.

## 10. Admission-window ablation

PSRL admits `(staleness + 1) * batch_size` groups, which is two batches at staleness 1. The
deployment's verl sets `num_warmup_batches=2.0`, whose startup admission is
`floor(2 * batch) + batch`, three batches. The policy class default is `num_warmup_batches=1.0`,
which is also two batches. The b64 gap in Section 9 could therefore be the policy or the window, so
verl was re-run at `--warmup 1` on the same points, same threshold 2, with
`exclude=("rollout_step",)`:

| batch | placement | verl w1 (s) | verl w2 (s) | psrl (s) | w1 vs w2 | w1 vs psrl | w1 dropped | w1 KV per instance | w1 tokens/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | disaggregate | 21,099.2 | 29,643.5 | 22,005.6 | 1.405x | verl 4.3% faster | 32 | 0.26 | 5,503 |
| 32 | colocate | 19,884.0 | 23,999.0 | 19,138.1 | 1.207x | psrl 3.8% faster | 544 | 0.13 | 5,635 |
| 64 | disaggregate | 45,777.6 | 89,912.6 | 48,442.0 | 1.964x | verl 5.8% faster | 112 | 0.54 | 5,105 |
| 64 | colocate | 39,644.4 | 49,790.0 | 38,090.0 | 1.256x | psrl 3.9% faster | 1,216 | 0.28 | 5,597 |

The window explains almost the whole cross-policy gap:

- At b64 disaggregate, warmup 2 costs 89,913s and warmup 1 costs 45,778s, a 1.96x difference. At
  warmup 1 the verl arm drops 112 groups instead of 4,704, its per-instance KV falls from 0.93 to
  0.54, and its consumed tokens rise from 315k to 365k per group, close to PSRL's 369k. The 1.86x
  "PSRL is better" gap in Section 9 is 1.06x in verl's favor once the windows match.
- At colocate the same ablation removes 20% to 26% of the span and makes PSRL's 1.15x to 1.27x
  comparable to verl's 1.06x to 1.15x.
- The remaining policy difference within a few percent is the data handling: PSRL never drops,
  verl drops 32 to 1,216 groups depending on placement, and the two consume slightly different
  token mixes.

Two cautions: the warmup=1 colocate arms fail the consumed-work gate against their own
disaggregate arm (ratios 0.9650 at b32 and 0.9495 at b64), so those colocate ratios are measurement
ratios, not gate-clean speedups; and cross-policy spans are not work-equal for the same reason as
Section 9. The ablation's conclusion is about the *size* of the window effect, which is much larger
than either caution.

## 11. Not established

- **Cross-policy spans are not work-equal.** Verl and PSRL consume different group sets (verl drops,
  PSRL does not), so the absolute-span gap between policies measures their different data handling
  as much as their scheduling. Only the colocate-vs-disaggregate ratio within one policy is
  like-for-like.
- **The 5s handover is an assumption.** No measured sleep/wake or state-load time exists in this
  repo for this deployment. Section 7 bounds its effect.
- **One seed, one trace.** Every point is one deterministic run of the deployment's own agentic
  trace. No seed variance was measured.
- **Cost-model confidence.** Both arms use the `composed` kernel-table rollout model for TP2, the
  same model the earlier 9B reports flag as directionally informative rather than ground truth
  (`generation_attention` holdout MRE is above this project's 5% gate for this model). Training is
  the fitted Hydraulis artifact, whose own diagnostics record `dp_communication: ignored`: DP
  degree enters only as tokens per rank, so the disaggregate arm's DP2 is that token scaling rather
  than a measured DP2 cell, and both arms' training steps omit DP all-reduce cost.
- **Only TP2.** TP1 is not measured here, and the 16-GPU colocate pool would need 16 TP1 instances.
- **Wall times are not pure simulator cost.** The corrected sweep ran six points concurrently on a
  shared host, and the psrl sweep ran on a different host. Spans are deterministic and comparable;
  wall seconds are not.
- **The warmup ablation is a span comparison, not a wall comparison.** Its runs used
  `exclude=("rollout_step",)`; the exclude A/B above shows the simulation is identical, so spans are
  comparable, but the wall numbers are not directly comparable to the no-exclude sweep.
- **PSRL under colocate still uses a 35% to 37% serialized training share.** Whether a policy with a
  shorter training step, or a smaller model, would move the crossover was not tested.
