# Diagnosis report: ThunderAgent session tick on the 7B SWE-gym deployment

## 1. What was diagnosed

Experiment `swe_gym_7b_thunder_tick`, `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/swe_gym_7b_thunder_tick/summary.json`,
driver `workflow/validate/experiments/swe_gym_7b_thunder_tick.py`. One point, `kv0.60`, five arms, all gated by `validate`.

Workload in one line: SWE-agent-LM-7B agentic rollout, 8 instances at TP1, 27,985 KV blocks of 16 tokens per instance
(0.60 of the measured pool), 96 groups of 8 trajectories (768) admitted at t=0, 64 groups (512, about 27 turns each,
21.4k tokens of final context on average) consumed over 2 training steps of a fixed 208 s, `policy.staleness=1`, `request_num_balance`
with sticky pinning in every arm.

Rows chosen by `scripts/select.py` `pick(summary, "sticky_rnb")`:

| Row | Reason (select.py's own) | validate speedup (quoted) |
|---|---|---|
| `kv0.60/sticky_rnb` | best control span at point kv0.60 | 1.00 |
| `kv0.60/thunder_0.5s` | lowest gated speedup, the clearest loss | 1.74 |
| `kv0.60/thunder_5s` | highest gated speedup, the clearest win | 2.47 |
| `kv0.60/thunder_1s` | median gated speedup (`median_low`), the representative case | 2.26 |

The rule already contains the three rows you required. It adds 1 s and leaves out 20 s, so **the 20 s row was not replayed and
nothing below is measured about it.**

## 2. Session

| Item | Value |
|---|---|
| Git head | `493466b`, working tree already dirty at start. This run wrote nothing under `srl/` |
| Native engine | `srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so`, md5 `a9d0e1abc1fcc6ca1c6ab5a8dea3269b`, mtime 2026-11-09 01:02 |
| Preflight | exit 0, `blocking: []`, `warnings: []` |
| Tier snapshot | `/tmp/simrl_tier/thunder_tick_1111` taken before any work. The final check is in section 8 |
| Traces | `/tmp/simrl_analysis/swe_gym_7b_thunder_tick/<row>/`, 418 / 226 / 225 / 221 MB, none on the shared disk |
| Outputs | `outputs/analysis/swe_gym_7b_thunder_tick/<row>/{diagnosis.json,deepen.json,fidelity_round{0,1,2}.json}`, `paired.json`, `figures/` (461 KB) |
| Replay wall (final round) | control 71.3 s, 0.5 s 59.4 s, 1 s 54.5 s, 5 s 51.7 s. Diagnosis 10 to 22 s per row. No timeout |

The sweep ran with `log_telemetry=false`. The replays ran with full telemetry and `instance_detail`, and still matched the rows bit for bit.

## 3. Fidelity

All nine gated fields of `scripts/replay.py` `GATED_KEYS` matched exactly (float equality, tolerance 1e-9 relative was never needed) on every row,
in each of the three rounds, and also with the `session_hung` probe attached.

| Row | span | consumed_tokens | groups | mean_concurrency | peak | preemptions | versions | dropped |
|---|---|---|---|---|---|---|---|---|
| sticky_rnb | 2864.448364136168 | 10013919 | 64 | 49.03542773942026 | 64 | 74 | 2 | 0 |
| thunder_0.5s | 1649.3392225072805 | 10013919 | 64 | 33.268783109976575 | 64 | 2 | 2 | 0 |
| thunder_1s | 1265.2238919017339 | 10013919 | 64 | 32.46396062935662 | 64 | 6 | 2 | 0 |
| thunder_5s | 1161.8801717633833 | 10013919 | 64 | 32.13912193023395 | 64 | 0 | 2 | 0 |

The probe is therefore usable. Cross-source checks that gate the diagnosis (my readers, all four rows, all pass):
`tiling_is_exact`, `first_appearance_state_matches_resume` (0 of 13,627 turns differ), `decode_tokens_match`
(0 of 444, 496, 493, 507 clean trajectories differ), `hang_within_away` (thunder rows), `prefill_tokens_cover_fresh_tokens`.
The built-in checks did not run, see section 8.

## 4. Where the span went

Training is 2 x 208 s (the 1 s row's first step is 209.5 s, `dt` past its priced cost). Everything else is idle waiting for the next batch.

| Row | span | train | idle | idle share | idle before step 1 | idle before step 2 |
|---|---|---|---|---|---|---|
| sticky_rnb | 2864.4 | 416.0 | 2448.4 | 85.5% | 2448.4 | 0.0 |
| thunder_0.5s | 1649.3 | 416.0 | 1233.4 | 74.8% | 767.5 | 465.9 |
| thunder_1s | 1265.2 | 417.5 | 847.7 | 67.0% | 633.1 | 214.6 |
| thunder_5s | 1161.9 | 416.0 | 745.9 | 64.2% | 493.1 | 252.8 |

Idle breakdown by the binding trajectory's phases, clipped to the idle window, as shares of the window (each row sums to 1.000 within 0.003; the residual is the
completion lag in the next sentence). The binding trajectory is the member of the batch with the latest completion. Every nonzero wait ends within
1.94 s of the binding completion (largest engine step on these runs: 5 to 11 s), which is why I call it `completion`. The built-in 1e-6 s rule would call all
seven waits `unexplained` (2448.4, 767.5, 465.9, 633.1, 214.6, 493.1, 252.8 s, every idle second). The lags are 0.013, 1.941, 0.001, 0.465, 0.497, 0.099, 0.007 s.

| Row, step (rid, instance) | tool | hang | router | engine wait | prefill | decode state |
|---|---|---|---|---|---|---|
| sticky_rnb, 1 (rid 40, inst 0) | 0.025 | 0 | 0.009 | 0.310 | 0.021 | 0.635 |
| thunder_0.5s, 1 (rid 150, inst 6) | 0.575 | 0.026 | 0.005 | 0.010 | 0.019 | 0.363 |
| thunder_0.5s, 2 (rid 299, inst 3) | 0.165 | 0 | 0.011 | 0.124 | 0.037 | 0.664 |
| thunder_1s, 1 (rid 278, inst 6) | 0.052 | 0.055 | 0.002 | 0.014 | 0.015 | 0.862 |
| thunder_1s, 2 (rid 462, inst 6) | 0 | 0 | 0 | 0 | 0.004 | 0.993 |
| thunder_5s, 1 (rid 314, inst 2) | 0.499 | 0.052 | 0.019 | 0.023 | 0.022 | 0.385 |
| thunder_5s, 2 (rid 150, inst 6) | 0.044 | 0 | 0.003 | 0.010 | 0.022 | 0.922 |

"Decode state" means resident and fully prefilled, which is not the same as the engine decoding for it. The engine's steps under each trajectory's lifetime,
split by what the step was doing (prefill-attributed seconds from `rollout_step.dt_prefill`):

| Lifetime of the binding trajectory | in state, s | instance did prefill compute, s | instance did decode compute, s |
|---|---|---|---|
| sticky_rnb step 1: wait + prefill + decode state | 760.0 + 51.2 + 1554.1 | 701.9 + 50.6 + 1417.6 = 2170.1 (88.6% of its 2448 s) | 58.1 + 0.6 + 136.5 = 195.2 |
| thunder_0.5s step 2, inst 3 | 91.2 + 44.6 + 926.6 | 87.9 + 44.0 + 763.4 = 895.3 | 3.3 + 0.6 + 163.1 = 167.0 |
| thunder_5s step 2 | 4.5 + 14.3 + 398.4 | 4.5 + 14.0 + 168.5 = 187.0 | 0.0 + 0.3 + 229.8 = 230.1 |

Whole consumed set (512 trajectories), seconds of residency by engine state and what the engine was doing under them
(`population_engine_state_composition`): control 874,360 s, of which 92.1% under prefill-attributed steps and 7.9% under decode-attributed steps.
Thunder 0.5 s / 1 s / 5 s: 121,399 s (70.2% / 29.7%), 105,568 s (66.6% / 33.4%), 85,513 s (60.5% / 39.5%).

Fleet side (`agentic_ledger`), 8 instances:

| Row | fleet seconds | busy | prefill-attributed | decode-attributed | decode tokens | prefill tokens computed | prefix hit rate | recompute share of computed |
|---|---|---|---|---|---|---|---|---|
| sticky_rnb | 22,916 | 20,889 (91.2%) | 17,198 (82.3% of busy) | 3,691 | 3.21 M | 144.3 M | 40.9% | 91.4% |
| thunder_0.5s | 13,195 | 9,434 (71.5%) | 3,722 (39.5%) | 5,712 | 3.58 M | 30.5 M | 88.4% | 57.9% |
| thunder_1s | 10,122 | 8,356 (82.6%) | 3,208 (38.4%) | 5,148 | 3.50 M | 26.0 M | 90.0% | 50.8% |
| thunder_5s | 9,295 | 7,809 (84.0%) | 2,519 (32.3%) | 5,290 | 3.52 M | 20.4 M | 92.2% | 37.2% |

"Recompute" is exact in tokens: prefill tokens computed minus the tokens that had never been computed (prompts plus tool output, read from the request rows).
Seconds for it are only an estimate by token share: control 15,718 s, 0.5 s 2,157 s, 1 s 1,630 s, 5 s 938 s.
Decode tokens are within 12% across arms, so the control did the same useful decoding and spent 4.6 to 6.8 times the fleet time on prefill.

Cache survival at resume (13,115 resumed turns in every arm; cached fraction of the context when the turn first reached an instance):

| Row | under 5% | 5 to 50% | 50 to 95% | over 95% | mean |
|---|---|---|---|---|---|
| sticky_rnb | 9,443 | 372 | 1,131 | 2,169 | 0.239 |
| thunder_0.5s | 1,180 | 456 | 2,562 | 8,917 | 0.845 |
| thunder_1s | 925 | 426 | 2,625 | 9,139 | 0.865 |
| thunder_5s | 659 | 397 | 2,655 | 9,404 | 0.887 |

## 5. Bounds

The standard bounds (`bounds.py`) did not run, because they read the phase reconstruction, which refuses a run that parks trajectories. Two bounds were rebuilt in
`agentic_lifetime`, on the same cost model the engine used. Both hold the consumed set and every training duration fixed and ignore fleet capacity.

| Row | observed span | `span_solo_all` | headroom | `span_tail_only` | headroom |
|---|---|---|---|---|---|
| sticky_rnb | 2864.4 | 904.8 | 3.17 | 2863.0 | 1.0005 |
| thunder_0.5s | 1649.3 | 905.4 | 1.82 | 1641.6 | 1.0047 |
| thunder_1s | 1265.2 | 905.9 | 1.40 | 1258.0 | 1.0057 |
| thunder_5s | 1161.9 | 904.8 | 1.28 | 1148.6 | 1.0116 |

Assumptions, verbatim from the reader. `span_solo_all`: every consumed trajectory alone from admission, observed tool waits without hang, batch-one prefill of each turn's
new tokens only (priced as if no earlier context existed) and batch-one decode, no re-prefill, no fleet capacity limit; consumed set and training durations fixed; batches re-formed in solo completion order.
It is a floor set by the tool waits (slowest group alone finishes at 696.8 to 697.9 s), not a prediction. `span_tail_only`: only each step's binding trajectory runs alone, every other member keeps its observed
completion. I did the chain by hand for the control: step 1 starts when the second-latest member finishes, 1.4 s earlier, and step 2 follows at once, so the 1.0005 is arithmetic and not a clamp.

Reading: a single straggler is not the problem in any row (tail-only gains 0.05% to 1.2%). The control has a large floor gap (3.2x), so a mechanism that removes its contention has room.
ThunderAgent at 5 s is already within 1.28x of the floor, so little more is available from rollout contention there. The 0.5 s row has 1.82x of floor gap, of which section 7 places most on one instance.
Large headroom is necessary, not sufficient.

## 6. Fleet state

Busy fraction per instance (overlap of `rollout_step` segments with the window, over the width; values up to 1.01 are segments that overlap by about 1% on instance clocks), mean engine
state per instance, and the router queue. The router queue is empty (mean `queue_len` 0.0) in every idle window of every row, so the work was admitted and spread, not waiting at the gateway.

Idle windows:

| Row, window | width | busy by instance 0..7 | running / waiting per instance | mean KV | reserve-at-limit |
|---|---|---|---|---|---|
| sticky_rnb, before 1 | 2448.4 | 1.00 .93 .93 1.00 1.00 .91 1.00 .89 | 28.3 / 16.3 | 0.86 (peak 1.0) | binding group 5 reserved in buffer 1, v_traj 0 |
| thunder_0.5s, before 1 | 767.5 | .98 .70 .77 1.01 1.01 .95 .99 .71 | 15.8 / 2.3 | 0.46 (peak 1.0) | group 18, buffer 1 |
| thunder_0.5s, before 2 | 465.9 | .72 .75 .94 1.01 .77 .80 .73 .81 | 6.9 / 1.4 | 0.22 (peak 1.0) | group 37, buffer 1 |
| thunder_1s, before 1 | 633.1 | .97 .82 1.00 1.01 1.00 .91 1.00 .90 | 17.2 / 2.4 | 0.50 (peak 1.0) | group 34, buffer 0 then 1 |
| thunder_1s, before 2 | 214.6 | 1.00 1.00 .98 .99 .99 .99 1.00 1.00 | 9.2 / 1.8 | 0.26 (peak 0.82) | group 57, buffer 1 |
| thunder_5s, before 1 | 493.1 | 1.00 1.00 1.01 1.01 1.00 1.00 1.01 1.00 | 18.4 / 2.6 | 0.49 (peak 1.0) | group 39, buffer 0 then 1 |
| thunder_5s, before 2 | 252.8 | 1.00 .93 1.00 .93 1.00 1.00 1.00 .98 | 8.1 / 1.2 | 0.24 (peak 0.85) | group 18, buffer 1 |

Reserve-at-limit: at the start of 5 of 7 windows the binding group is reserved in buffer 1 with `v_traj` 0, and in the other two (1 s and 5 s, step 1) it moves from buffer 0 to buffer 1 inside the window. The run's `policy.staleness` is 1, so `buffer_id - v_traj` equals the
horizon once it is in buffer 1, and its reservation cannot move later. I read this from the `buffer` stream by hand, not from the built-in reader, and I did not read the replay's `cfg.staleness_horizon`.

Instance imbalance, whole run (`per_instance`, plus the last consumed completion on each instance from the request rows; trajectory placement is identical in every arm, 64 consumed trajectories per instance):

| Row | busy s per instance | CV | prefill tokens computed per instance, M | last consumed completion per instance, s |
|---|---|---|---|---|
| sticky_rnb | 2815 2486 2479 2758 2717 2429 2809 2394 | 0.064 | 19.3 17.7 17.4 19.5 18.2 16.6 19.3 16.3 | 2620 2301 2278 2561 2513 2223 2631 2192 |
| thunder_0.5s | 1107 885 1137 **1636** 1375 1212 1158 925 | 0.191 | 3.6 2.6 2.9 **9.6** 3.8 2.7 3.0 2.4 | 789 565 621 **1441** 859 739 824 553 |
| thunder_1s | 979 852 1011 1229 1170 1030 1181 906 | 0.122 | 2.7 2.4 3.5 **5.9** 2.9 2.4 3.7 2.5 | 628 564 689 **1050** 790 738 **1057** 573 |
| thunder_5s | 929 954 996 952 1058 1053 1038 828 | 0.074 | 2.5 2.4 2.6 3.0 2.3 2.4 3.1 2.2 | 582 566 593 688 768 856 954 545 |

## 7. Paired diff

Control to each treatment, component by component. All consumed-set numbers are summed over the 512 consumed trajectories.

| Component | control | 0.5 s | 1 s | 5 s |
|---|---|---|---|---|
| span, s | 2864.4 | 1649.3 | 1265.2 | 1161.9 |
| idle before step 1 / step 2, s | 2448.4 / 0.0 | 767.5 / 465.9 | 633.1 / 214.6 | 493.1 / 252.8 |
| fleet busy, s | 20,889 | 9,434 | 8,356 | 7,809 |
| fleet prefill-attributed, s | 17,198 | 3,722 | 3,208 | 2,519 |
| fleet decode-attributed, s | 3,691 | 5,712 | 5,148 | 5,290 |
| recompute prefill tokens, M | 131.8 | 17.6 | 13.2 | 7.6 |
| resumed turns with under 5% of context cached | 72% | 9.0% | 7.1% | 5.0% |
| consumed residency: tool, s | 64,484 | 65,340 | 65,258 | 64,947 |
| consumed residency: hang, s | 0 | 20,974 | 20,078 | 21,048 |
| consumed residency: router queue, s | 8,392 | 2,908 | 2,665 | 2,478 |
| consumed residency: engine wait, s | 295,823 | 7,248 | 5,572 | 3,512 |
| consumed residency: prefill state, s | 22,756 | 8,228 | 7,481 | 6,443 |
| consumed residency: decode state, s | 555,780 | 105,924 | 92,514 | 75,557 |
| consumed lifetime total, s | 947,235 | 210,621 | 193,569 | 173,986 |
| binding trajectory step 1: lifetime / tool / hang / solo | 2448 / 60 / 0 / 105 | 766 / 441 / 20 / 575 | 633 / 33 / 35 / 143 | 493 / 246 / 26 / 283 |
| hang episodes (all 768 trajectories) / mean s / p90 s | 0 | 665 / 32.1 / 101 | 619 / 32.4 / 109 | 414 / 50.9 / 154 |
| instance busy CV | 0.064 | 0.191 | 0.122 | 0.074 |

What moved, ranked by fleet seconds:

1. **Prefill compute, down 13.5k to 14.7k fleet seconds**, almost all of the change in fleet busy time (down 11.5k to 13.1k). The cause is recompute tokens (131.8 M down to 17.6 M, 13.2 M and 7.6 M),
   and the cause of that is the cache: parked contexts survive the park, so a resumed turn finds 85% to 89% of its context cached instead of 24%.
2. **Engine wait fell 41 to 84 times and decode state 5 to 7 times in consumed residency**, since residents no longer sit behind other requests' re-prefill chunks
   (92% of residency under prefill-attributed steps in the control, 60% to 70% in the thunder rows).
3. **A new phase, hang, costs 20k to 21k s of consumed residency**, about 10% to 12% of the thunder rows' lifetime. It is not on the critical path:
   the binding trajectories were hung for 20.2 and 18.7 s (0.5 s), 34.9 and 9.0 s (1 s), 25.6 and 93.2 s (5 s), 0.9% to 9.8% of their lifetimes.
   Hang is concentrated in the largest sessions: the top third by tokens holds 61% to 71% of hang seconds (0.5 s: 15,075 of 21,333).
4. Decode-attributed seconds went up by 1.4k to 2.0k fleet seconds even though decode tokens moved by at most 12%, because batches are smaller. Not attributed any further here.

Between treatments, 0.5 s against 5 s (span +487.4 s: +274.4 s in the first window, +213.1 s in the second):

- Fleet busy +1,625 s (prefill +1,203, decode +422), fleet idle +2,275 s (3,761 against 1,486 fleet seconds).
- The whole tail sits on instance 3. Its last consumed trajectory completes at 1441 s, the other seven between 553 and 859 s. In the 5 s row the seven slowest span 545 to 954 s with no outlier.
- Instance 3 computes 9.55 M prefill tokens against 2.4 to 3.8 M elsewhere; that one instance holds 6.6 M of the 10.0 M extra prefill tokens computed in the 0.5 s row against the 5 s row.
- Instance 3's mean KV, in 100 s buckets, is 0.91 to 0.97 from 300 to 700 s and 0.83 to 0.97 from 700 to 1300 s, with 17 to 27 running and 2 to 6 waiting. In the 5 s row it is 0.48 to 0.67 until 500 s, then drains.
  In the 0.5 s row 4 to 9 sessions stay hung on instance 3 until about 900 s; in the 5 s row the hung count peaks higher (16 in 100 to 200 s) and is gone by 500 s.
  Figure: `outputs/analysis/swe_gym_7b_thunder_tick/figures/instance3_timeline.png`.
- The second-window binding trajectory in the 0.5 s row is rid 299, which is pinned to instance 3.
- The same trajectory, rid 150 (group 18, 441 s of tool wait), binds step 1 in the 0.5 s row (765.5 s, hung 20 s) and step 2 in the 5 s row (953.9 s, hung 93 s).
  The 5 s tick hangs the heaviest-tool trajectory longer and still finishes the run sooner, because no instance straggles.
- The 1 s row is intermediate: instances 3 and 6 both finish late (1050 and 1057 s), CV 0.122, instance 3 computes 5.9 M tokens.
- Not supported: that the tick's own alignment cost explains 0.5 s. Engine step counts are 624k (0.5 s), 537k (1 s) and 558k (5 s), not ordered by tick frequency.

## 8. Stops and failures

1. **The built-in phase reconstruction refuses this run.** `srl/diagnosis/readers/base.py`, `ReaderContext._reconstruct`, raises `UnsupportedRun` because the `request` stream has `park` rows. Result: all three
   default readers (`attribution`, `headroom`, `fleet_state`) were skipped with that message, `diagnosis.json` held no numbers, the four standard figures were skipped (`figures_skipped`), and
   `scripts/deepen.py` `unexplained_share` raised `KeyError: 'steps'` (`deepen.py:52`). I did not edit `srl/`. What the docs allow, and what I did: three scratch readers
   (`agentic_lifetime`, `agentic_ledger`, `agentic_hang`), one scratch probe (`session_hung`), an own driver (`_run_row.py`) with its own `unexplained_share`, and three own figures.
2. **A first cross-source check failed on all three thunder rows, and I changed how the check is phrased.** The check was "the time a trajectory is resident in `instance_detail` lies inside its request-stream
   engine spans". It failed on 39, 31 and 11 of 512 trajectories (0.5 s, 1 s, 5 s), worst by 4.2, 8.1 and 1.0 s, and passed on the control. The cause is not the reconstruction. A tick-continued session's `resume` row
   is stamped later than the instance's own record of the same turn. By turns: 509, 501 and 348 turns (3.7%, 3.7%, 2.6% of 13,627), by up to 2.5, 2.6 and 2.2 s, 556, 461 and 261 s in total, and on 28, 36 and 13 turns the resume row is
   stamped after that turn's own `park` row (21.4, 20.0 and 5.1 s). In every turn the first `instance_detail` record carries exactly the `ctx` the resume row carries (0 of 13,627 differ), so it is one event stamped by two clocks.
   The control has none. Tool-return resumes are stamped at the tool's fire time and do not show it. That matches the tick path in `Simulator._session_tick`, which writes the `resume` row at `self.t`, the aligned global clock,
   where `_resume_from_tool_call` uses the tool's own `t_event`. I did not prove that is the cause, and fixing it is an `srl/` change that I cannot make.
   Per non-negotiable 3 this is a standing disagreement, not a pass. I assigned instance records to turns by `generated`, tiled against the request rows' spans, and report the lead as its own term (`engine_clock_lead`), 0.26%, 0.24% and 0.15% of consumed
   lifetime and at most 4.5 s on any binding trajectory (rid 462, 1 s row). The phase numbers for the thunder rows carry that residual. A person should decide whether it is acceptable and whether the tick path should be stamped at the tick instant.
3. Checks I wrote that failed for reasons of my own and were corrected, not loosened: the decode-token check missed the token emitted by the step that finishes a prefill (credited in every state now), and
   missed the ambiguity of two neighbouring turns sharing a `generated` value (assigned by window overlap now). A "final dispatch equals first residency" check was dropped: `dispatch_time` is not the first residency time (median 1.0 s earlier).
4. The probe's hang total is a little low against the exact figure. `away(thunder) - away(control)` is the hang, since the workload's tool latency per turn is the same in every arm: 96% to 98% of turns match the control exactly.
   Totals: 21,830 s paired against 20,974 s probe (0.5 s), 20,852 against 20,078 (1 s), 21,511 against 21,048 (5 s), so the probe reads 2.2% to 3.9% low, and no turn disagrees by more than 2.9 s. Only about one turn in three agrees within 1 s.
   The probe starts each hang after the clock alignment. The section 4 and 7 hang numbers use the probe; the paired totals are in `paired.json`.
5. Hand-rolled differences from the pipeline's definitions: `wait_cause` uses a lag bound (section 4); the engine-state classification counts a queued resident whose `prefilled` does not advance as `engine_wait`,
   not as prefill as `timeline.py` does; busy fractions can reach 1.01.
6. `tier_check.py check --unit analysis` returned `blocking` with two files this run did not write: `examples/analysis/rollout_fit_vs_real_itl.py` and `examples/simulate/swe_gym_7b.sh`.
   Both have mtime 01:34:00.985 and 01:34:00.988, 11 minutes after my snapshot (01:22) and 3 ms apart, which is a single operation by another actor, and my commands only ever ran `bash swe_gym_7b.sh` through the driver.
   Replays after that time (rounds 1 and 2) still matched the rows bit for bit. `requires_noop_proof` is false. I did not undo anything. The unit's own diffs under `srl/` are empty.
7. Rounds: round 0 (all readers skipped), round 1 (readers and the probe), round 2 (same replays, readers revised once to add the whole-population composition and the solo bound, so round 2 was re-run once and replaced).
   `deepen.py decide` returns `cap` (three rounds). Unexplained share, by my own definition: 1.0, then 5e-6 control, 1.6e-3, 1.1e-3, 1.4e-4 for 0.5 s, 1 s, 5 s.
8. No timeouts, no livelock, no replay disagreed with its row.

## 9. Ranked hypotheses

No speedup is claimed. Each hypothesis names the measurement and the `validate` experiment that would falsify it. Shares are of the row's own idle time.

1. **The control's idle time is cache loss: parked contexts are evicted before the session returns, so every resumed turn re-prefills most of its context, and every resident advances at the speed of those re-prefills.**
   Share of the control's idle: 88.6% (2170 of 2448 s of the binding trajectory's life was under prefill-attributed engine steps), against 2.5% tool wait. Supporting: 91.4% of prefill tokens are recompute; 72% of resumed turns found under 5% of their context cached;
   KV mean 0.86 with a waiting queue of 16 per instance; the fleet spent 82% of busy time in prefill; the working set is 96 trajectories of about 21k final tokens against 447,760 tokens of KV per instance.
   Falsify with `validate`: the control at `kv_blocks` scaled so contexts fit (for example x4). If recompute tokens do not fall to near the fresh-token floor and the span does not approach the thunder rows, the cause is not capacity-driven eviction.
2. **ThunderAgent wins by holding sessions back so the resident working set fits, and pays for it in hang time that is off the critical path.** Share of the thunder rows' idle: hang is 2.6% to 5.5% of the step-1 binding window and 0 in the step-2 windows, while recompute tokens fall 87% to 94%.
   Supporting: cached fraction at resume 24% to 85% to 89%; prefill-attributed fleet seconds down 13.5k to 14.7k; 21k s of hang concentrated in the largest third of sessions. Falsify: the 5 s row with `buffer_per_session` raised until nothing hangs, which should reproduce the control;
   if the recompute stays low with nothing hung, hang is not the mechanism.
3. **The 0.5 s tick is worse because one instance tips into a KV-saturated re-prefill state and becomes the straggler.** Share of the 0.5 s row's idle: 37.8% directly (the 465.9 s second window, binding rid 299 on instance 3), and the 274 s by which its first window is longer than the 5 s row's is
   not shown to be the same instance, since that window's binding trajectory (rid 150) is on instance 6 and 57.5% tool wait. Supporting: instance 3 alone holds 6.6 M of the 10.0 M extra prefill tokens, KV 0.91 to 0.97 for 400 s and 0.83 to 0.97 for 600 s more, last consumed completion 1441 s against at most 859 s elsewhere; the 1 s row shows the same on two instances at a shorter tail (1050, 1057 s); the 5 s row has no outlier.
   Proposed mechanism, not demonstrated: a short tick re-admits hung sessions as soon as `remaining > buffer_per_session`, which keeps the instance at the capacity edge, so the growth of running sessions evicts parked contexts and feeds more recompute, while a 5 s tick leaves slack between a release and the next continue.
   Falsify, two experiments. (a) Run the 0.5 s tick with `buffer_per_session` raised, or with a minimum dwell between a hang and a continue. If the span stays at 0.5 s's, the headroom story is wrong. (b) Rotate the group-to-instance placement by a few instances and rerun 0.5 s and 5 s. If the late instance follows the trajectories rather than the tick, it was placement luck.
4. **Not supported by this diagnosis: the tick's alignment cost.** Engine steps are not ordered by tick frequency (624k, 537k, 558k for 0.5 s, 1 s, 5 s). Falsify: count aligned ticks directly with a `session_tick` event probe, which needs a `HOOKS` entry that does not exist.
5. **Decode-attributed fleet seconds rose 1.4k to 2.0k seconds under ThunderAgent for a similar number of decoded tokens.** Unexplained here. Candidate: smaller batches on a draining fleet.

## 10. Not established

- One workload, one seed, one KV scale. The late instance in the 0.5 s row may be luck of this placement; hypothesis 3 is a candidate, not a result.
- The 20 s row was not replayed, so why 0.5 s is worse than 20 s is not measured. By trend over the three replayed ticks (tail 1441, 1057, 954 s) it would follow, but the 20 s row is itself 5.7% slower than 5 s and this diagnosis does not explain that.
- Recompute seconds are an estimate by token share. Tokens are exact.
- Both bounds ignore fleet capacity and price each turn's prefill without earlier context. They are floors, not targets.
- 26% to 34% of finished-turn decode tokens in every arm go to trajectories that are never consumed (the 32 look-ahead groups, 256 trajectories, admitted at t=0 and live for most of the run). How much of the control's contention they cause was not measured.
- The thunder rows' phase numbers carry the clock lead of section 8 item 2, at most 0.26% of lifetime.
- The reserve-at-limit reading was done by hand from `buffer` and not through a reader.
- The probe sees hang at event granularity and starts about 1 s late per episode.
- Nothing here says the simulator matches a real engine; the real-run alignment table in `examples/simulate/swe_gym_7b.sh` is the evidence for that, and it reports an unresolved per-token gap.
