# Diagnosis report: ThunderAgent session tick on the 7B SWE-gym deployment, as a hypothesis tree

Follows `2026-11-11-swe-gym-7b-thunder-tick.md`, which said where the time went. This one asks why.

## 1. What was diagnosed

Experiment `swe_gym_7b_thunder_tick`, `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/swe_gym_7b_thunder_tick/summary.json`,
driver `workflow/validate/experiments/swe_gym_7b_thunder_tick.py`, one point `kv0.60`, five arms. The caller named all five rows,
so `scripts/select.py` was not used, and this time the 20 s row is included (the earlier report skipped it).

| Row | span, s | validate speedup (quoted) | why chosen |
|---|---|---|---|
| `kv0.60/sticky_rnb` | 2864.4 | 1.00 | control, phenomenon A |
| `kv0.60/thunder_0.5s` | 1649.3 | 1.74 | worse than 1 s, phenomenon B |
| `kv0.60/thunder_1s` | 1265.2 | 2.26 | the 0.5 s comparison |
| `kv0.60/thunder_5s` | 1161.9 | 2.47 | fastest, the reference |
| `kv0.60/thunder_20s` | 1228.1 | 2.33 | worse than 5 s, phenomenon C |

Workload in one line: SWE-agent-LM-7B agentic rollout, 8 instances at TP1, 27,985 KV blocks of 16 tokens (447,760 tokens) per instance, 96 groups of 8
trajectories (768) admitted at t=0, 64 groups (512) consumed over 2 training steps of 208 s, `request_num_balance` with sticky pinning in every arm.

One shared tree, `outputs/analysis/swe_gym_7b_thunder_tick/hypotheses.json`, because the hypotheses are about contrasts between rows. Each node names the rows it used.

## 2. Session

| Item | Value |
|---|---|
| Git head | `f7daea9`, working tree dirty at start and edited by another actor during the session (section 8) |
| Native engine | `srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so`, md5 `a9d0e1abc1fcc6ca1c6ab5a8dea3269b` |
| Preflight | exit 0, `blocking: []`, `warnings: []` |
| Tier snapshot | `/tmp/simrl_tier/thunder_hyp_1112`, taken at 01:14 before any work |
| Traces | `/tmp/simrl_analysis/swe_gym_7b_thunder_tick/<row>/` (local disk) |
| Replay wall | 57 to 66 s with both probes, 51 s with the session_hung probe and the three baseline readers. No timeout |
| Model | every `add`, `conclude`, probe, reader and decision was made at the caller's own model. No Haiku step |

Scratch files written (all under `workflow/analysis/experiments/`): probe `session_capacity`; readers `hyp_evidence.py` (`hyp_resume_cache`, `hyp_instance_load`,
`hyp_residency`, `hyp_tick`, `hyp_edge`, `hyp_pool`, `hyp_nearfull`, `hyp_cohort`, `hyp_release`); drivers `_hyp_run.py` (replay, gate, run readers), `_hyp_read.py` (readers on an
already-gated trace), `_pinned_demand.py`. Reused: probe `session_hung`, readers `agentic_lifetime`, `agentic_ledger`, `agentic_hang`.

## 3. Fidelity

All nine gated fields of `scripts/replay.py` `GATED_KEYS` matched exactly on every row in every replay: round `probes` (probes `session_hung` and `session_capacity` attached,
`fidelity_probes.json`) and round `base` (probe `session_hung`, `fidelity_base.json`). The 0.5 s row was replayed a third time to restore its capacity-probe trace and matched again.
The `spec` stored in each fidelity file equals the row's own `replay.spec` and is identical between the two rounds (checked in code, 5 of 5 rows). The two probes are therefore usable.
Probe attach is not what the gate tests alone: the sweep ran `log_telemetry=false`, the replays ran full telemetry with `instance_detail`, and still agreed bit for bit.

| Row | span | consumed_tokens | groups | mean_concurrency | peak | preemptions | versions | dropped |
|---|---|---|---|---|---|---|---|---|
| sticky_rnb | 2864.448364136168 | 10013919 | 64 | 49.03542773942026 | 64 | 74 | 2 | 0 |
| thunder_0.5s | 1649.3392225072805 | 10013919 | 64 | 33.268783109976575 | 64 | 2 | 2 | 0 |
| thunder_1s | 1265.2238919017339 | 10013919 | 64 | 32.46396062935662 | 64 | 6 | 2 | 0 |
| thunder_5s | 1161.8801717633833 | 10013919 | 64 | 32.13912193023395 | 64 | 0 | 2 | 0 |
| thunder_20s | 1228.1421399992464 | 10013919 | 64 | 34.718722098249614 | 64 | 1 | 2 | 0 |

Cross-source checks, all pass on all five rows: `tiling_is_exact`, `first_appearance_state_matches_resume`, `decode_tokens_match`, `hang_within_away` (thunder rows),
`prefill_tokens_cover_fresh_tokens`, and the new `turn_decomposition_covers_computed_prefill` of `hyp_resume_cache` (request-row estimate of computed prefill tokens against
`rollout_step.n_prefill_computed`, within 0.2% on the rows where it was printed, tolerance 10%).

## 4. Where the span went

Training is 2 x 208 s in every row. Everything else is idle waiting for the next batch. Binding trajectory of each window from `agentic_lifetime`.

| Row | span | train | idle before step 1 | idle before step 2 | idle share | binding rid, step 1 / 2 |
|---|---|---|---|---|---|---|
| sticky_rnb | 2864.4 | 416 | 2448.4 | 0.0 | 85.5% | 40 / 286 |
| thunder_0.5s | 1649.3 | 416 | 767.5 | 465.9 | 74.8% | 150 / 299 |
| thunder_1s | 1265.2 | 416 | 633.1 | 214.6 | 67.0% | 278 / 462 |
| thunder_5s | 1161.9 | 416 | 493.1 | 252.8 | 64.2% | 314 / 150 |
| thunder_20s | 1228.1 | 416 | 647.8 | 164.4 | 66.1% | 286 / 500 |

Binding-trajectory lifetime over its window (seconds; tool wait, hang, router queue, engine wait, prefill, decode state):
control step 1 60 / 0 / 23 / 760 / 51 / 1554; 5 s step 1 246 / 26 / 9 / 11 / 11 / 190, step 2 440 / 92 / 4 / 5 / 16 / 398; 20 s step 1 58 / 0 / 8 / 13 / 16 / 550,
step 2 439 / 69 / 1 / 24 / 24 / 462. Wait cause is `completion` in every window (lags 0.00 to 2.29 s). The 20 s row loses 154 s to the 5 s row in the first window and wins 88 s back in the second.
The 20 s row's step-1 binding trajectory (rid 286) was hung 0 s, so tick latency did not hold it up (node H6).

Fleet side (`agentic_ledger`):

| Row | busy share | prefill-attributed s | decode-attributed s | prefill tokens computed (M) | recompute tokens (M) | prefix hit rate |
|---|---|---|---|---|---|---|
| sticky_rnb | 91.2% | 17,198 | 3,691 | 144.3 | 131.8 | 40.9% |
| thunder_0.5s | 71.5% | 3,722 | 5,712 | 30.5 | 17.6 | 88.4% |
| thunder_1s | 82.6% | 3,208 | 5,148 | 26.0 | 13.2 | 90.0% |
| thunder_5s | 84.0% | 2,519 | 5,290 | 20.4 | 7.6 | 92.2% |
| thunder_20s | 84.9% | 3,245 | 5,098 | 26.7 | 14.0 | 89.7% |

Decode tokens are within 12% across arms (3.21M to 3.58M). The control spent 4.6 to 6.8 times the thunder rows' fleet time on prefill for the same decoding.

## 5. Bounds

Both rebuilt in `agentic_lifetime` on the cost model the engine used, both hold the consumed set and every training duration fixed and ignore fleet capacity.
`span_solo_all` assumption verbatim: every consumed trajectory alone from admission, observed tool waits without hang, batch-one prefill of each turn's new tokens
only (priced as if no earlier context existed) and batch-one decode, no re-prefill, no fleet capacity limit; batches re-formed in solo completion order.
`span_tail_only`: only each step's binding trajectory runs alone.

| Row | observed | `span_solo_all` | headroom | `span_tail_only` | headroom |
|---|---|---|---|---|---|
| sticky_rnb | 2864.4 | 904.8 | 3.17 | 2863.0 | 1.0005 |
| thunder_0.5s | 1649.3 | 905.4 | 1.82 | 1641.6 | 1.0047 |
| thunder_1s | 1265.2 | 904.9 | 1.40 | 1258.0 | 1.0057 |
| thunder_5s | 1161.9 | 904.8 | 1.28 | 1148.6 | 1.0116 |
| thunder_20s | 1228.1 | 904.8 | 1.36 | 1205.6 | 1.0187 |

The solo floor is set by tool waits (slowest group alone: 696.8 s), not by anything the scheduler does. A single straggler is not the problem in any row. The headroom is large in the
control only, and that is where a mechanism would have room. It is necessary, not sufficient.

## 6. Fleet state

Idle windows (busy fraction by instance 0..7, mean running / waiting per instance, mean KV):

| Row, window | width | busy by instance | running / waiting | KV |
|---|---|---|---|---|
| sticky_rnb, before 1 | 2448 | 1.00 .93 .93 1.00 1.00 .91 1.00 .89 | 28.3 / 16.3 | 0.86 |
| thunder_0.5s, before 1 | 767 | .98 .70 .77 1.01 1.01 .95 .99 .71 | 15.8 / 2.3 | 0.46 |
| thunder_0.5s, before 2 | 466 | .72 .75 .94 1.01 .77 .80 .73 .81 | 6.9 / 1.4 | 0.22 |
| thunder_1s, before 1 | 633 | .97 .82 1.00 1.01 1.00 .91 1.00 .90 | 17.2 / 2.4 | 0.50 |
| thunder_1s, before 2 | 215 | 1.00 1.00 .98 .99 .99 .99 1.00 1.00 | 9.2 / 1.8 | 0.26 |
| thunder_5s, before 1 | 493 | 1.00 1.00 1.01 1.01 1.00 1.00 1.01 1.00 | 18.4 / 2.6 | 0.49 |
| thunder_5s, before 2 | 253 | 1.00 .93 1.00 .93 1.00 1.00 1.00 .98 | 8.1 / 1.2 | 0.24 |
| thunder_20s, before 1 | 648 | 1.00 .92 .98 1.00 1.01 .90 1.00 .92 | n/a | 0.51 |
| thunder_20s, before 2 | 164 | 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 | n/a | 0.27 |

Per instance, whole run (`hyp_instance_load`): last consumed completion in seconds.

| Row | instances 0..7, last consumed completion | recompute prefill, M tokens | seconds at KV >= 0.9 |
|---|---|---|---|
| sticky_rnb | 2620 2301 2278 2561 2513 2223 2631 2192 | 17.6 16.1 15.8 17.9 16.7 15.2 17.6 14.8 | 2191 2019 1973 2225 2145 1905 2224 1844 |
| thunder_0.5s | 789 565 621 **1441** 859 739 824 553 | 1.9 0.9 1.2 **8.1** 2.2 1.1 1.4 0.8 | 108 32 44 **808** 134 56 47 7 |
| thunder_1s | 628 564 689 **1050** 790 738 **1057** 573 | 1.0 0.8 1.9 **4.4** 1.4 0.8 2.0 0.9 | 28 18 110 **398** 71 18 144 19 |
| thunder_5s | 582 566 593 688 768 856 954 545 | 0.8 0.8 1.0 1.2 0.7 0.9 1.5 0.6 | 3 20 16 28 2 20 73 1 |
| thunder_20s | 696 608 637 **926** **1020** 750 854 602 | 1.5 1.3 1.6 **3.3** **2.7** 0.9 1.7 0.9 | 65 90 70 **318** 183 27 103 23 |

## 7. Paired diff

Control to thunder 5 s, component by component, the contrast phenomenon A is about:

| Component | control | 5 s |
|---|---|---|
| span, s | 2864.4 | 1161.9 |
| resumed turns peaking at instance KV >= 0.9 while away | 9,166 of 18,660 (49%) | 499 of 19,766 (2.5%) |
| mean cached fraction at resume, KV peak >= 0.9 | 0.02 (0.9-0.97), 0.01 (>= 0.97) | 0.30, 0.03 |
| mean cached fraction at resume, KV peak < 0.5 | 0.90 | 0.93 |
| recompute tokens at resume (M) | 130.8 | 7.5 |
| re-prefill inside a turn after preemption (M) | 1.15 | 0.11 |
| turns resumed on another instance | 0 | 0 |
| running contexts as share of pool, over seconds at KV >= 0.9 | 0.94 | 0.95 |
| running contexts as share of pool, all time | 0.75 | 0.28 |
| never-consumed trajectories' share of running KV token-seconds | 2.2% | 19.4% |
| never-consumed trajectories' share of recompute tokens | 0.16% | 8.4% |
| fleet seconds at KV >= 0.9 | 16,527 | 164 |

The control's pool is full of running contexts. When an instance is at 0.9 or above, running residents alone account for 0.94 of the pool, so parked caches have almost nothing left and
a returning session finds none. Thunder 5 s keeps the running set at 0.28 of the pool on average, and reaches the 0.9 band for only 164 fleet seconds.

Between thunder rows (recompute at resume, M tokens; fleet seconds at KV >= 0.9; held-with-room share of hang): 0.5 s 17.3, 1,235, 16%; 1 s 12.9, 807, 18%; 5 s 7.5, 165, 18%; 20 s 13.8, 878, 21%.
Span order from slowest is control, 0.5, 1, 20, 5 s; recompute order is control, 0.5, 20, 1, 5 s. They differ by one swap (1 s and 20 s), a Spearman of 0.9 on five points. That is
correlation across five rows of one seed, not a causal result.

## 8. Stops and failures

**Stop kind: `cap`.** The tree holds 10 nodes, 0 open, 3 below 0.8: H4 (0.70), H8 (0.65), H10 (0.50). Not `converged`, so I did not declare it. What the cap left open is in section 9.

1. No replay failed fidelity, no cross-source check failed, no timeout, no livelock.
2. **An overwritten evidence file.** Re-running a row with a different probe set removes the trace's earlier probe files (`JsonlStore(overwrite=True)`). I replayed all five rows with only `session_hung`
   for the baseline readers after H4 had already pointed at `probe/session_capacity.jsonl`, which deleted it. I replayed the 0.5 s row again with both probes (matched again), so the pointer is valid. The pointer is to a file under `/tmp`, which
   does not survive a reboot. The durable evidence is in `outputs/analysis/.../diagnosis_hyp.json`.
3. **Two garbled sentences in frozen conclusions.** Conclusions cannot be rewritten, so the corrections are here. H1's observed text ends "94% of them recompute at <0.7" for the 5 s row: it is meaningless;
   what the data say is that 16,941 of the 5 s row's 19,766 resumes (86%) saw peak usage below 0.7. H5's observed text contains the fragment "against 5.4-9.7M... fresh work of 1.4M": the facts are instance 3's computed prefill 9.55M, of which
   fresh 1.42M and recompute 8.13M. H4's observed text compares "32 of 100 excursions preceded by a continue" with a chance rate "about 14%". **I did not compute that chance rate.** It was an estimate in my head and should be ignored. The
   comparable measured figure is the 5 s row's 6 of 23 (26%). That is why H4 is held at 0.70 and its mechanism half is unsupported.
4. **Other actors edited `srl/` during the session.** `tier_check.py check --unit analysis` lists 34 blocking paths. None is mine: this session wrote only under `workflow/analysis/experiments/`, `workflow/analysis/reports/` and `outputs/analysis/`.
   mtimes show `srl/simulator/simulator.py` at 01:15:14, `srl/component/rollout/router/strategy.py` 01:15:21, `srl/config/schema.py` 01:24:06, `srl/simulator/config.py` 01:24:09 and `srl/cli/main.py` 01:42:11,
   against my snapshot at 01:14:18, while the replays ran from 01:15 to 01:48. Every replay, including those after the last edit, matched its row bit for bit. I did not undo anything.
   `requires_noop_proof` is false.
5. The earlier report's section 8 items 1 and 2 (built-in reconstruction refuses the run; resume rows lead the instance clock) no longer apply on this tree: `engine_clock_lead` is 0 in all five rows and the standard
   `tiling_is_exact` and `first_appearance_state_matches_resume` checks pass. The cause is a fix in `srl/` made between the two sessions, not anything this analysis changed.

## 9. Hypothesis tree

```
H1 [A: control (sticky_rnb) 2.5x slower than thunder 5s] confirmed 0.85: Capacity eviction while parked: in the control the running sessions over-commit the 27,985-block pool, so LRU eviction frees a parked session's cached blocks during its tool wait, and every resumed turn re-prefills most of its context. Thunder 5s avoids this by holding sessions so the resident working set fits.
H2 [A: control (sticky_rnb) 2.5x slower than thunder 5s] refuted 0.95: Placement, not capacity: sticky pinning does not hold in the control, so a resumed turn is dispatched to an instance other than the one that holds its cached context, and the cache hit is lost by routing rather than by eviction.
H3 [A: control (sticky_rnb) 2.5x slower than thunder 5s] refuted 0.90: Interference from the never-consumed look-ahead groups: the 256 trajectories (32 groups) admitted at t=0 and never consumed take a disproportionate share of the control's fleet prefill compute and KV residency, and the thunder scheduler relieves the consumed batch by holding them back.
H4 [B: tick 0.5s (1649s) much slower than 1s (1265s)] confirmed 0.70: Eager re-admission saturates one instance: with a 0.5s tick, hung sessions are continued as soon as an instance frees capacity, packing the late instance (instance 3 in the earlier report) to its KV limit, so parked contexts are evicted there and recompute concentrates on it; that instance is the straggler.
  H8 [B: tick 0.5s (1649s) much slower than 1s (1265s)] confirmed 0.65: Edge packing: a short tick keeps every instance that holds sessions at the top of the pool, because it continues a held session the moment the scheduler's estimate says it fits, and that estimate is looser than real block usage; so the near-full band is entered by the scheduler's own continues and the time spent there shrinks as the tick lengthens.
H5 [B: tick 0.5s (1649s) much slower than 1s (1265s)] refuted 0.90: Pinned-workload imbalance, not tick-induced saturation: the placement is identical in every arm, and the instance that straggles at 0.5s simply holds the heaviest pinned consumed work (fresh prefill, decode and tool-bound long sessions), so it bounds the step whenever the others drain early. The tick only decides which row exposes it.
H6 [C: tick 20s (1228s) slower than 5s (1162s)] refuted 0.85: Tick latency on the critical path: with a 20s tick a withheld session waits for the next tick even when its instance already has room, so hang seconds that capacity did not require are added to turns of trajectories that bind a step.
  H9 [C: tick 20s (1228s) slower than 5s (1162s)] refuted 0.80: Overshoot goes unrestrained between ticks: with a 20s tick the near-full band is mostly reached by growth of running sessions while nothing is held on that instance and no tick has yet fired, so the late instances at 20s are not edge-packed (H8) but unthrottled.
    H10 [C: tick 20s (1228s) slower than 5s (1162s)] inconclusive 0.50: Burst release: a long tick lets sessions pile up and then releases several onto the same instance at one instant, whose own re-prefills evict each other's caches and carry the instance across the edge while held sessions are still waiting; so the cost of a continue grows with the size of the cohort released with it.
H7 [B: tick 0.5s (1649s) much slower than 1s (1265s)] refuted 0.85: Alignment tax: every tick that can act (any session hung, or an instance over reservation) rolls the fleet back and realigns every instance to the tick instant, which cuts the engine's iteration batches; at 0.5s this happens about twice as often as at 1s and adds engine segments and per-step overhead across the fleet, independent of which instance straggles.
```

### Confirmed nodes

**H1 (0.85), phenomenon A, the control is slow because its live set fills the pool and the returning session finds its cache gone.**
Share of idle: the control's whole idle (2448 s, 85.5% of its span). Its binding trajectory spent 2170 of 2448 s under prefill-attributed engine steps (earlier report, reproduced by `agentic_lifetime`), and 99.1% of
its recompute tokens are at resume, not after a preemption (74 preemptions in the run). Dose-response: cached fraction at resume is 0.90 when the instance peaked below 0.5 while the session was away and 0.01 to 0.02 when it peaked at 0.9 or above;
94% of recompute tokens sit in the second group. Not the tool wait (2.5%) and not routing (H2). Supporting but not cited in the node: `hyp_pool` shows running residents alone fill 0.94 of the pool whenever an instance is at 0.9 or above, so parked caches are squeezed out by the live set,
which is the over-commit half of the claim.
Evidence: `outputs/analysis/swe_gym_7b_thunder_tick/kv0.60_sticky_rnb/diagnosis_hyp.json#hyp_resume_cache.by_peak_kv_usage_while_away`, `...#hyp_resume_cache.tokens`, `kv0.60_thunder_5s/diagnosis_hyp.json#hyp_resume_cache`, `kv0.60_sticky_rnb/diagnosis_hyp.json#hyp_pool`.
Falsify with `validate`: the control with `kv_blocks` scaled so the running set fits (about x4). If recompute tokens do not fall to near the fresh floor, or the span does not approach the thunder rows, the cause is not capacity. The prediction's weak part: away duration matters much less in the control (49% of resumes under 5% cached even when away under 2 s)
because the pool is already saturated, while in the 5 s row it matters a lot (0.3% to 98%). That fits capacity saturation, and does not fit pure age-based expiry.

**H4 (0.70), phenomenon B, the 0.5 s straggler is one instance sitting at the edge.**
Share of the 0.5 s row's idle: the second window (466 s, 37.8% of its 1233 s idle) is bound by rid 299, pinned to instance 3, and instance 3's last consumed completion is 1441 s against 553 to 859 s elsewhere. Instance 3: 808 s at KV >= 0.9 (46 excursions) against 7 to 134 s; resumed turns parked on it find 0.69 cached against
0.87 to 0.91; recompute 8.13M tokens against 0.8 to 2.2M. The 1 s row shows the same signature on instance 3 (and 6) at smaller size and 20 s on instances 3 and 4, so the instance is not special to 0.5 s.
The scheduler had it held at the edge (probe: median remaining capacity 3k to 17k tokens of 447,760 over 300 to 1300 s, 5 to 7 sessions held on it). What is NOT established: that continues are what push it there (the cause half). See the correction in section 8.
Evidence: `kv0.60_thunder_0.5s/diagnosis_hyp.json#hyp_instance_load`, `#hyp_edge`, `#hyp_resume_cache.by_instance_parked_on`, `/tmp/simrl_analysis/swe_gym_7b_thunder_tick/kv0.60_thunder_0.5s/probe/session_capacity.jsonl`.
Falsify with `validate`: 0.5 s with `buffer_per_session` raised, or the instance 3 pinned trajectories rotated by a few instances, rerun with 0.5 s and 5 s.

**H8 (0.65), child of H4, a shorter tick keeps held instances nearer the top of the pool.**
Dwell-weighted median KV usage over instance-time with a session held there: 0.71 (0.5 s), 0.64 (1 s), 0.55 (5 s), 0.62 (20 s); fleet seconds at KV >= 0.9 with a session held there: 970, 613, 138, 711. Ordered as predicted over 0.5, 1, 5 s but missing the predicted 0.85 level at 0.5 s, and 20 s breaks the monotone trend.
Share of idle: not apportioned to idle seconds, since this is a state of the fleet, not a window. Evidence: `kv0.60_thunder_{0.5s,1s,5s,20s}/diagnosis_hyp.json#hyp_nearfull`. Falsify with `validate`: the same 0.5 s row with a minimum dwell between hang and continue.

### Refuted nodes

- **H2 refuted (0.95)**: 0 of 18,660 control resumes ran on another instance. `hyp_resume_cache.resumed_on_another_instance`, `hyp_instance_load.turns_resumed_on_another_instance`.
- **H3 refuted (0.90)**: the 256 never-consumed trajectories hold 2.2% of the control's running KV token-seconds and 0.16% of its recompute tokens, against a one-third rid share. They are starved by the control and hold 19.4% in the 5 s row. `hyp_residency`.
- **H5 refuted (0.90)**: instance 3's pinned consumed work (fresh + decode tokens 1.39M) ranks 4th of 8, range 1.32 to 1.43M, and its sum of final contexts is within the others' range; 85% of its computed prefill in the 0.5 s row is recompute. The same placement finishes instance 3 at 688 s in the 5 s row. `hyp_instance_load`, `pinned_demand.json`.
  (The earlier report's hypothesis that the late instance may be "placement luck" is therefore not supported in its simple form. A subtler placement effect is not excluded: which sessions are co-resident on instance 3 at which time is not placement-fixed and was not tested.)
- **H6 refuted (0.85)**: at 20 s, 21.3% of hang seconds are spent with room for the session (waiting for the tick) against 17.8% at 5 s, below the 30% predicted and 3.5 points apart; the 20 s binding trajectories were hung 0 s and 69 s against 26 s and 93 s at 5 s. Median wait from "fits" to continue is 14.6 s at 20 s against 4.3 s at 5 s, so tick latency is real in aggregate but off the critical path. `hyp_tick`.
- **H7 refuted (0.85)**: 4.4% of the 0.5 s row's rollout_step segments end within 10 ms of a tick, under the 5% bar. Segments are 88.4k, 91.5k, 93.9k, 90.2k for 0.5, 1, 5, 20 s, so the shortest tick has the fewest. The earlier report's item 4 (alignment cost not supported) is now backed by a direct tick count: acted ticks 297, 201, 73, 33. `hyp_tick`.
- **H9 refuted (0.80)**: 19% of the 20 s row's near-full seconds have nothing held on the instance; 81% coexist with a held session. 20 s has 6.4x the 5 s row's unheld near-full seconds (167 vs 26 s), but they are a minority. `hyp_nearfull`.

### Left open by the cap

- **Why 20 s is slower than 5 s (phenomenon C) is only half answered.** H6 and H9 rule out tick latency and unrestrained growth. H10 (burst release) is inconclusive at 0.50: release cohort size does rise with the tick (mean per instance 1.75, 1.86, 2.04, 3.21; share in cohorts of 3 or more 43%, 45%, 52%, 79%),
  but cached fraction of returns in simultaneous groups is as low in the no-scheduler control as in the 20 s row, so the cost of a burst is not separated from the cost of any simultaneous return. What is known is the descriptive part: 20 s has 878 near-full seconds against 165 at 5 s, 711 of them with a session held, on instances 3 and 4.
- **H4/H8 mechanism**: whether the scheduler's own continues are what push the instance across the edge. A causal test needs a `validate` arm (dwell, or buffer raised), not another replay.
- **Instance 3's recurrence.** Instance 3 is the worst instance in 0.5, 1 and 20 s and is not the heaviest by pinned demand (H5). Why the same instance is the one that crosses the edge in three of four tick rows is not explained.
- **The order of 1 s and 20 s.** 20 s has more recompute (13.8M vs 12.9M) and more near-full time (878 vs 807 s) than 1 s yet a shorter span (1228 vs 1265 s). The chain from recompute to span passes through which instance and which step the late work lands on; not modelled here.

## 10. Not established

- One workload, one seed, one KV scale, one placement. Three tick values below the optimum plus one above make a dose-response of four points.
- The tree conclusions rest on correlation and ordering across rows. The only causal tests available inside this unit are replays of the same spec, which cannot change a knob. Every mechanism claim says what the `validate` run would be.
- "Evicted" is inferred from a missing prefix hit, not observed as an eviction event; no stream records one.
- The scheduler capacity numbers from `session_capacity` are the scheduler's estimate (`total_tokens` with its prefix-cache credit), not measured blocks.
- Both bounds ignore fleet capacity and price each turn without earlier context. They are floors, not targets.
- The unconsumed look-ahead trajectories are 19% of running KV token-seconds at 5 s. Whether they should count as load the run owes is a question about the workload, not the scheduler.
- Nothing here says the simulator matches a real engine. No speedup is claimed; all spans are the `validate` numbers.

## Plugins that proved themselves

For a person to decide on promotion, none moved. `workflow/analysis/experiments/probes/session_capacity.py` (ran on all five rows, silent on none, fidelity unchanged) is the only observation
of the scheduler's own capacity arithmetic. `workflow/analysis/experiments/readers/hyp_evidence.py` readers `hyp_resume_cache` (ran on all five rows, passes its own cross-check), `hyp_instance_load` and `hyp_nearfull`
(all five rows). `hyp_cohort` is weak (it mixes coincident tool returns) and should not be promoted; `hyp_release` is the better cohort measure.
