# Plain validate: drain-resume-clock-main/1 (kind fidelity, no speedup claimed)

Change: `_Drain.run` resumes a weight publish at `max(self.t, self.resume_at)` instead of `self.resume_at`
(one line in `srl/forecast/drain.py`, carried from 869c749 onto main as it now stands). Flag is null.
Arms: `base` in workspace `root` (main checkout, HEAD 155f16b, `srl/` clean) and `head` in workspace
`drain-resume-clock-main` (5f80589 = 155f16b plus that one line).
Driver: `/apdcephfs_zwfy/share_303760348/lhy/SimRL/workflow/validate/experiments/drain_resume_clock.py`, reused unchanged
(sha256 `456dedec9e8a...`, md5 `0a29b9f4630f9f986ae0eba4098a58d2` in both trees, and the same bytes the previous round ran).
Deliverable: `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/drain_resume_clock_main/summary.json`
(six keys: `rows`, `summary`, `gates`, `workspaces`, `ok`, `control_failures`).
Per-field base/head/previous-head comparison:
`/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/drain_resume_clock_main/comparison_base_head_previous.json`.

## In plain words

- **c0, does head equal base at `disagg_default` on all nine fields: yes, exactly.** `span` is 60.20064730001029 on both
  sides to the last bit; `consumed_tokens` 112652, `consumed_groups` 192, `tokens_per_group` 586.7291666666666,
  `mean_concurrency` 20.08944092701993, `peak_concurrency` 33, `preemptions` 458, `versions_done` 12, `dropped` 0.
  The default strategy never builds a `_Drain` at all: the engagement probe counted **0** drain runs at this point
  while counting 5,601 at the other one.
- **c1, does head differ from base at `disagg_inventory_deadline`: yes, on three of the four fields.**
  `span` 35.01572439999996 to 34.85354319999999 (-0.162181 s, -0.4632%), `mean_concurrency` 12.684807682831519 to
  12.6226898493126, `peak_concurrency` 19 to 23. `preemptions` is 0 on both arms, so it cannot differ; the contract's
  `differs` rule is satisfied by the other three.
- **c2, is consumed work within 1% there: yes, exactly equal.** `consumed_tokens` 112652 on both (`ratio` 1.0) and
  `consumed_groups` 192 on both (`ratio` 1.0), 12 of 12 versions, not livelocked, `dropped` 0.
- **How head compares with the previous round's head rows (which ran on d7248c5 + the same fix): every field is
  identical except `span`.** `span` is 60.20064730001029 vs 60.19665410000931 at `disagg_default` (+3.9932e-3 s,
  +0.0066% relative) and 34.85354319999999 vs 34.85124470000001 at `disagg_inventory_deadline` (+2.2985e-3 s, +0.0066%
  relative). The default-point shift is exactly the size the previous round measured between 155f16b and d7248c5
  (+0.0066%); at the inventory point that earlier comparison was twice as large relative (+0.0138%), so the offset is
  not a constant across points, only small. `consumed_tokens`, `consumed_groups`,
  `tokens_per_group`, `mean_concurrency`, `peak_concurrency`, `preemptions`, `versions_done`, `dropped` and `livelocked`
  match the previous round's head rows exactly at both points. So the fix behaves the same on top of 155f16b as it did
  on top of d7248c5: it moves the inventory point by about -0.46% of span and leaves the default point alone.

## Gated table

| point | base span | head span | head/base - 1 | mean_conc base -> head | peak base -> head | preemptions | consumed_groups | tokens_per_group drift |
|---|---|---|---|---|---|---|---|---|
| disagg_default | 60.20064730001029 | 60.20064730001029 | 0.0000% | 20.0894 -> 20.0894 | 33 -> 33 | 458 -> 458 | 192 / 192 | 0.0000% |
| disagg_inventory_deadline | 35.01572439999996 | 34.85354319999999 | -0.4632% | 12.6848 -> 12.6227 | 19 -> 23 | 0 -> 0 | 192 / 192 | 0.0000% |

No speedup is claimed. The summarizer's `geomean_speedup` 1.00465 is over one point and is read only as "the two
trajectories differ", not as a performance result.

## Gate results

Per-point upstream gates (run completed, `consumed_groups`, `tokens_per_group`) pass on both rows of both arms;
`control_failures` is empty.

`treatment_differs` **fails at `disagg_default`** and the summary's `ok` is therefore false. That is the c0 contract
holding, not a defect: the contract asks for identity on exactly the fields the gate treats as evidence of wiring
(`span`, `consumed_tokens`, `mean_concurrency`, `peak_concurrency`), and all four are equal, as they must be on a
strategy that never constructs a `_Drain` (probe: 0 drain runs). At `disagg_inventory_deadline` the same gate passes
with only `consumed_tokens` in `identical_on`.

Set-level gates: `same_code` passes (one fingerprint per workspace over 4 rows, root `56921fe954a5`, head
`674aa654335e`), `same_driver` passes (driver `456dedec9e8a` on 4 rows).

## Session facts

- Root immediately before the base run: `git rev-parse HEAD` = `155f16bae55c6e1bc14f398d4bc7b658a061e2c0`;
  `git status --porcelain -- srl/` empty (recorded in `base_root_head.txt` and `base_root_srl_status.txt`, the latter
  0 bytes). Full `git status --porcelain` at that moment: ` M workflow/proposal/memory/lessons.md`,
  ` M workflow/validate/memory/lessons.md`, `?? notes/design/wall-time-hotspots.md`,
  `?? workflow/validate/reports/2026-11-29-drain-resume-clock-1-plain-validate.md` (`base_root_status.txt`).
  Root held no uncommitted `srl/` files, so no separate `clean` arm was needed this round.
- The base rows reproduce the previous round's base rows bit for bit at both points (same spans and same
  fingerprint `56921fe954a5`), which is the evidence that today's `root` is the tree the previous round ran as base.
- Head workspace: HEAD `5f80589a49139fb7dc846d313a084ad1e60cf946`, `git status --porcelain` empty before and after the
  runs, parent commit `155f16b`, its whole diff from `155f16b` is `srl/forecast/drain.py` plus two test mirrors.
  Not committed anywhere; left clean.
- Preflight under `workspace run` exited 0 on both sides. `dirty_srl_files` empty, `blocking` empty, one warning on
  each: `SIMRL_KV_CACHE is unset. Every run re-probes KV capacity.` (Fine here: no run re-sizes KV; both points use the
  probed default.)
- Interpreter in every command: `/apdcephfs_zwfy/share_303760348/lhy/anaconda3/envs/dryrun-rl/bin/python`.
  `srl.__file__` printed and asserted under the tree on every run: `/apdcephfs_zwfy/share_303760348/lhy/SimRL/srl` for
  base, `.../workspaces/drain-resume-clock-main/srl` for head, same for the probe runs.
- `tier_check.py check --unit validate`: `blocking` empty.
- Every arm pins `backend="native"` (the driver asserts `logging.engine`), telemetry `off` on every row. This workload
  is deterministic and no seed variance was measured; the probe runs reproduced both spans exactly.

## Mechanism: the changed line is reached and changes the clock

`/apdcephfs_zwfy/share_303760348/lhy/SimRL/workflow/validate/experiments/drain_resume_clock_probe.py` (diagnostic only,
writes no rows; `probe_head.txt` / `probe_base.txt` next to the summary) patches `_Drain._resume` and counts, at the
moment a resume is entered, whether the clock had already carried past `self.resume_at`. On head at
`disagg_inventory_deadline`: 5,601 drain runs, 3,018 of them with interrupts, 3,018 interrupts scheduled, 2,824 resumes,
of which **2,112 (74.8%) had the clock already past `resume_at`, totalling 6.023 s of clock the base rule would have
rewound**. The same probe on base counts zero, by construction: `run` assigns `self.t = self.resume_at` before `_resume`
is entered, so the information is already gone. The probe also ran the default point on both trees: 0 drain runs, and
span 60.20064730001029 on each, so the default path never reaches the changed line.

These counts match the ones the previous round's head run reported (2,112 of 2,824 publishes, 3,018 interrupts
scheduled), consistent with its `mean_concurrency` and `peak_concurrency` matching today's head exactly.

## Not established

- Any performance effect. The proposal's prediction (`span` decrease by 1% at named points) has `points` empty and no
  speedup is claimed; the -0.463% is a wiring demonstration at one point, and the previous round's grid showed 15 of 19
  completing cells did not move at all.
- How often the fix changes a run at other workload shapes. The point was chosen in the previous round after looking at a
  20-cell `kv_blocks` x `max_concurrent_seqs_per_instance` grid; it is not a typical effect size, and no new grid was run.
- Why the main-branch refactor shifts `span` at all, by +0.0066% to +0.0138% relative on the two points. Not
  investigated here; it touches no other measured field.
- Replay fidelity under `telemetry_level="full"`. No full-telemetry re-run was made, so whether the batched and unbatched
  paths agree on this workload is untested here. Every row carries `row_id`, `rerun` and `code`, so one can be made.
- The `refutes_if` clause about drain finish times matching an engine driven by the Simulator's publish rule within
  1e-6 relative is a unit-level claim, not checked by these runs.
- Single deterministic workload per point, analytic cost model (`UnifiedRoofline` + `FixedTrainingLatency`), native
  backend only, not a real-engine run.
