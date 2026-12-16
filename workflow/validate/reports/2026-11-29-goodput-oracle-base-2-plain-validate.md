# goodput-oracle-base/2 plain validate (kind fidelity, no speedup claimed)

## Answer in plain words

All five contracts hold at the points as written. The one the brief expected to fail, c2, did not: `disagg_inventory_deadline`
is identical between `base` and `head_off` on all nine contract fields and byte-identical on every telemetry stream
(`request`, `train`, `buffer`, `gateway`, `rollout_step`). It also matches the `clean` extraction of 3301092 exactly, so the
shared root did not move under the base run.

- **c0 holds.** `disagg_default`, base vs head_off, nine fields identical.
- **c1 holds.** `colo_default` and `hybrid_default`, base vs head_off, nine fields identical, both on the C++ engine.
- **c2 holds at this point, but the code does not guarantee it.** The reviewer's mechanism is real and I measured it (next
  section). It changed what the forecast prices in 33 of 478 decisions, by 0.72 to 1.45 s on the predicted training-finish
  time, and flipped none of 1430 option comparisons. A placement decision did not flip. A small side grid (not the contract)
  shows it can move a run: 3 of 18 cells differ, by 0.019% of span.
- **c3 holds.** `head_off_native` vs `head_on`, nine fields identical in all three placements, and the `request`, `train`,
  `buffer`, `rollout_step` and `gateway` streams are byte-identical too (15 of 15 file pairs). `forecast.jsonl` exists only
  on the `head_on` arm, so the observer was running.
- **c4 holds.** `inventory_deadline` differs from the default on the same native engine under colocate (span -3.55%,
  mean concurrency +6.8%, peak 21 to 25) and under hybrid (span +5.31%, preemptions 4 to 0, peak 33 to 32). On hybrid the
  consumed set also changed (+2.84% tokens per group), so that is a different run, not a faster or slower one.

The forecast is not as tight as expected. On rows where nothing was queued or placed afterwards, the predicted second-buffer
trigger is early by 0.036 s at most under disagg, 0.107 s under colocate and 0.039 s under hybrid, against an expected 0 to
0.005 s. Every such gap is negative (the forecast fires early). That is a finding, not a contract.

`summary.json` says `ok: false`. That is the contracts holding, not a defect: `gates.combine` fails `treatment_differs` on any
pair that is identical, and the one other failure is `tokens_per_group` on `hybrid_default/head_deadline` (above). No control
failed to finish.

## c2 in detail

**Measured result.** span 34.85354319999999 on `base`, `clean`, `head_off`; consumed_tokens, consumed_groups,
tokens_per_group, mean and peak concurrency, preemptions, versions_done, dropped all equal. Delta on every field is zero.

**Does the point set `staleness_horizon=0`?** No. It is 3 (the previous round's value). So `PlanSession.deadline_of` is not a
second reason c2 could move here: its fallback reads `runtime.horizon`, which is 3 in both trees. Not tested at 0.
The side grid ran staleness 1 and 3 only.

**What `stage_in_flight` did, measured.** I wrapped `InventoryDeadline.select_context` and the `compare` name the strategy
module imported, in all three trees, on this point, and logged every decision (probe in
`workflow/validate/experiments/goodput_oracle_base_2_probes/probe_decisions.py`, output in `outputs/simulate/goodput_oracle_base_2/probes/`).

| quantity | base / clean | head |
|---|---|---|
| decisions | 478 | 478 |
| chosen instance sequence | identical | identical |
| decisions deferred (None) | 7 | 7 |
| option comparisons | 1430 | 1430 |
| decisions whose priced window owed an in-flight interrupt | not a concept | 33 |
| train_end elements that moved | | 60 (30 in buffer 0, 30 in buffer 1) |
| size of that move | | 0.72 to 1.45 s, mean about 1.0 s |
| comparison results that flipped | | 0 |

Why nothing flipped: the owed interrupt lands on every instance in the same way, so it shifts every option's pipeline by the
same amount and the difference `compare` reads is unchanged. Of the 15 comparisons that touched a moved element, 13 were ties
and 2 were decided by a 0.024 s gap against eps 0.02, both the same on each side. 962 of the 1430 comparisons are eps ties, so
most choices fall through to the least-loaded tie-break, which is why the point is insensitive.

**Side grid (supplementary, not contracted, not in `summary.json`).** `disagg_inventory_deadline` over kv_blocks {960, 1200,
1600} x max_seqs {12, 16, 24} x staleness {1, 3}, root vs round workspace, nothing else changed. 15 of 18 cells identical on
all measured fields. 3 differ, all at max_seqs 12 and staleness 3, one per kv_blocks value: span 36.85670040 on root, 36.86361360
on head, +6.9 ms (+0.019%), preemptions 0 on both. No cell livelocked. So the claim "the pre-round path decides the same
placements" is true at the contract point and at 83% of a neighbourhood grid, and false in at least one region.
The contract's `unchanged_tolerance: 0.0` would fail there.

## Contract table

Spans at full precision. Both arms of each contract ran the same code except where the contract names a different workspace.

| contract | points | verdict | evidence |
|---|---|---|---|
| c0 | disagg_default | holds | 9 of 9 fields identical (span 34.7153419) |
| c1 | colo_default, hybrid_default | holds | 9 of 9 identical (span 69.94559240000008, 48.98011089999998; hybrid preemptions 4 on both) |
| c2 | disagg_inventory_deadline | holds | 9 of 9 identical (span 34.85354319999999), streams byte-identical |
| c3 | disagg, colo, hybrid default | holds | 9 of 9 identical each, streams byte-identical, `forecast.jsonl` on `head_on` only |
| c4 | colo_default, hybrid_default | holds | colo span 69.94559240 to 67.45948300; hybrid span 48.98011090 to 51.58095570 |

c4 fields that differ (off_native to deadline):

| point | span | mean_concurrency | peak | preemptions | consumed_tokens | tokens_per_group |
|---|---|---|---|---|---|---|
| colo_default | 69.9456 to 67.4595 (-2.486 s) | 13.686 to 14.611 | 21 to 25 | 0 to 0 | equal | equal |
| hybrid_default | 48.9801 to 51.5810 (+2.601 s) | 11.189 to 12.541 | 33 to 32 | 4 to 0 | 109544 to 112652 | 570.54 to 586.73 (+2.84%) |

**What c4 does and does not show.** It shows the strategy runs under both shared placements (it was refused under full colocate
before the round) and its choices change the run. In the head tree under hybrid it deferred 134 of 625 decisions, and 168 of
625 were priced with an owed interrupt on the window. Under colocate it deferred 7 of 568 and no decision carried an owed
interrupt, so under colocate the steering comes through the window's trigger and train_end alone. It does not isolate the
window: `inventory_deadline` also moves the disagg span by 0.4% against `request_num_balance` (34.8535 vs 34.7153), so some of
the difference under colo and hybrid is the strategy itself. An ablation that holds the strategy and swaps the window would be
needed for that, and does not exist here.

## The clean arm and the base arm

- Root at the base run: `git rev-parse HEAD` = 33010920f2c9a2942e38dc3e525b3dbea1edac89 before and after. `git status
  --porcelain` = ` M workflow/proposal/memory/lessons.md` only, before and after. `srl/` clean. Saved in
  `outputs/simulate/goodput_oracle_base_2/base_state.txt`.
- `clean`: `git archive 3301092` into `/tmp/gob2_clean`, 1361 files checked with `git hash-object` against `git ls-tree -r -z`,
  0 mismatches (first attempt reported one only because the ls-tree text output quotes a non-ASCII path; `-z` fixes it). Launched
  from inside the tree with `SIMRL_CODE_ROOT=/tmp/gob2_clean`, `SIMRL_CODE_FINGERPRINT=git-archive-3301092...` and
  `PYTHONPATH=/tmp/gob2_clean`. `srl.__file__ = /tmp/gob2_clean/srl/__init__.py`. Driver bytes identical to the other two trees.
- Per-field comparison, all nine fields at all four points, `base` vs `clean` vs `head_off`: identical in every cell. Full
  table in `outputs/simulate/goodput_oracle_base_2/comparison.json`. `base` has no moved-main contamination.
- `clean` is not in `summary.json`.

## Forecast accuracy

Source: `forecast.jsonl` of `head_on`, rows with `n_priced_queued == 0 and n_placed_after == 0`, gap = `predicted_trigger` minus
`realised_trigger`. One decode iteration is about 0.005 s. Every kept row had a finite predicted trigger and no instance was
skipped.

| placement | rows kept of all | distinct observations | gap min | gap max | median abs | at 0 | within 0.005 | beyond 0.005 |
|---|---|---|---|---|---|---|---|---|
| disagg | 5 of 202 | 5 | -0.0360 | -0.0024 | 0.0034 | 0 | 3 | 2 |
| colocate | 24 of 382 | 24 | -0.1065 | -0.0001 | 0.0192 | 0 | 9 | 15 |
| hybrid | 18 of 472 | 18 | -0.0393 | 0.0000 | 0.0144 | 2 | 7 | 11 |

Findings:

- **Larger than one decode iteration.** 2 of 5, 15 of 24 and 11 of 18 kept rows are beyond 0.005 s. The worst is 0.107 s under
  colocate (about 21 iterations), 0.036 s under disagg (7) and 0.039 s under hybrid (8).
- **One direction.** Every nonzero gap is negative: the forecast fires early. A rate error on the decode drain would do that, but
  I did not diagnose the cause.
- **Not simply proportional to lead.** Under colocate the worst row has a 0.82 s lead and the next ones fall as the lead falls
  (0.106, 0.083, 0.071, 0.047 at leads 0.82, 0.78, 0.71, 0.53), but one row at a 1.7 s lead has a gap of 0.0001, and another at
  0.14 s has 0.036.
- **The two hybrid zeros** are rows whose instance had zero resident jobs priced.
- **Small sample.** Only 5, 24 and 18 observations survive the filter (the rest priced queued jobs or saw a later placement), at one
  workload and one seed. Unfiltered rows have much larger gaps (max 0.57 s disagg and colocate, 1.15 s hybrid) but those mix in
  admission, which the filter exists to remove.
- Not contracted, per the brief.

## Session

- Preflight under `workspace run root` and `workspace run goodput-oracle-base` both exit 0, no blocking. Warning on both:
  `SIMRL_KV_CACHE is unset`. Not relevant here, `kv_blocks` is set explicitly so nothing re-probes.
- Interpreter `/apdcephfs_zwfy/share_303760348/lhy/anaconda3/envs/dryrun-rl/bin/python` confirmed before every run, and
  `srl.__file__` was printed and asserted under the intended tree in every run (root `srl/`, workspace `srl/`, `/tmp/gob2_clean/srl/`).
- Workspace `goodput-oracle-base` at 233db11, `git status --porcelain` empty before and after, nothing committed there.
- `gates.py combine` on `base.json` + `head.json`: `same_code` pass with one fingerprint per workspace
  (root 587c8423cdc7, workspace 7da85fd0fc44), `same_driver` pass (f55f06857e9b on 16 rows), `control_failures` {}.
  Every `head_*` row carries fingerprint 7da85fd0fc44, the workspace at 233db11.
- Driver `workflow/validate/experiments/goodput_oracle_base_2.py` (gitignored), identical bytes in root, workspace and clean tree.
  Rows are built with `rerunspec.attach`, `build(spec, output_dir)` exists.

## Setup

One workload on every point: `UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7)`, `FixedTrainingLatency(2.0)`, 2 instances
of one GPU each, `batch_size=16`, `n_versions=12`, `staleness_horizon=3`, `PSRLPolicy`, `kv_blocks=960`,
`max_concurrent_seqs_per_instance=16`, `training_dp=2`, lifecycle sleep 0.7 s and wake 0.4 s, `weight_load_time=0`.
Placement by `shared_gpus`: 0 disagg, 2 colocate, 1 hybrid. For hybrid the table has training claiming GPU 0 and GPU 2, so
`conflicts_of(table.training)` is `{rollout:0}`, a proper non-empty subset of `{rollout:0, rollout:1}` (checked on every row,
recorded as `sleeps_for_training`). `from_rollout_widths([1, 1], 2, shared_gpus=1)` is legal because 1 ends on an instance boundary.
Every row runs at telemetry level `full` with a store, so every arm logs the same way and c3's "instance stream written" holds.
`head_deadline` uses the same `inventory_deadline` arguments (none, defaults) as the `disagg_inventory_deadline` point.

**Engagement.** All four `inventory_deadline` rows completed (12 of 12 versions, 192 groups, `livelocked` false). At 960 blocks and
16 seqs `inventory_deadline` neither livelocks nor sits at one decision: it made 478, 568 and 625 decisions on the three points.

## Gated table

Output of `gates.py combine` (control `base`). No speedup is claimed. With `base` as control, ten identity pairs fail
`treatment_differs` because they are identical, which is what c0, c1, c2 and c3 ask for. Counting only what the gate says:

| row | speedup vs base (spans only) | gate failed |
|---|---|---|
| disagg_default/head_off, head_off_native, head_on | 1.0000 | treatment_differs (identical) |
| colo_default/head_off, head_off_native, head_on | 1.0000 | treatment_differs (identical) |
| hybrid_default/head_off, head_off_native, head_on | 1.0000 | treatment_differs (identical) |
| disagg_inventory_deadline/head_off | 1.0000 | treatment_differs (identical) |
| colo_default/head_deadline | 1.0369 | none |
| hybrid_default/head_deadline | 0.9496 | tokens_per_group (ratio 1.0284 against `base`) |

Those speedups are against `base` at the default strategy, not against `head_off_native`. The c4 pair is
`head_off_native` vs `head_deadline` and is in the section above. `base` is C++ and `head_deadline` is native, and
`head_off_native` equals `base` on every field, so the two controls agree. Runs are deterministic and no seed variance was measured.

## Not established

- That the window steers a decision, as distinct from `inventory_deadline` simply being a different strategy. No ablation.
- That c2 holds anywhere except this point and the side grid. It fails at max_seqs 12, staleness 3, by 0.019% of span. It was
  not run at staleness 0, nor on a longer or larger workload, nor at other training costs, nor with a different seed.
- Any forecast-accuracy claim beyond 47 filtered observations on one workload. The cause of the early bias is undiagnosed.
- Anything about real systems. The model is the analytic roofline and fixed training latency.
- A speedup. `hybrid_default/head_deadline` consumed a different set of groups and cannot be read as one.
- Whether root stays stable. `srl/` was clean at the base run and `base`, `clean` and `head_off` agree, so a move in `srl/` would
  show here, but `workflow/proposal/memory/lessons.md` was modified in root by another session, which no run reads.

## Artifacts

- Summary: `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/goodput_oracle_base_2/summary.json`
- Per-field comparison, base vs clean vs head: `.../goodput_oracle_base_2/comparison.json`
- Rows per side: `.../goodput_oracle_base_2/sides/{base,head,clean}.json`
- Telemetry per row: `.../goodput_oracle_base_2/telemetry/{root,head,clean}/<arm>/<point>/`
- Probes and side grid: `.../goodput_oracle_base_2/probes/`, scripts in `workflow/validate/experiments/goodput_oracle_base_2_probes/`
