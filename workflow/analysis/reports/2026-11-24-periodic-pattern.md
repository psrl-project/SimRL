# Why the PSRL disaggregated run beats in pairs, and why nothing inside this policy removes it

The fleet fills, drains, and goes empty, and the trainer runs two steps back to back and then waits,
because the admission policy only ever lets two batches exist at once: with staleness 1, a second
batch is reserved the moment the first is, so one of every two batches is already sitting ready when
its turn comes and the other is not yet, whichever way the clock happens to fall. That is the whole
period, and it is exact rather than approximate -- it was tested at a second batch size and the same
rule explained every step's outcome there too. About a third of the run is the trainer waiting for
this reason; the fleet going empty is not a second problem, it is the same one seen from the rollout
side, since the fleet empties inside the training steps themselves and not while the trainer waits
(only 10 s of its 2582 idle seconds overlap a wait). None of the three changes this question asked
about -- shortening the slow first fill, letting a batch count as ready before all sixteen groups
land, or costing out the weight hand-off across the four instances -- turns out to be a lever here:
each one is blocked by the same gate, by a state the admission code simply does not have, or by a
simplification that, if corrected, would only make the run longer, never shorter. What this changes
is where not to look next: not at this gate, not at this policy, as it stands.

## 1. What was diagnosed

Experiment `colocate_vs_disagg_9b_psrl`, row `b16/psrl_disaggregate`, re-run through
`prepare.py --row` with full telemetry in workspace `colocate-vs-disagg` (fingerprint
`b41d7084e89f83584de9da1e22aa2de05640041c`). Qwen3.5-9B on the real SkyRL SWE-Gym agentic trace,
rollout on 4 instances of TP2 (8 GPUs), training on 8 GPUs (TP2/PP1/CP2->DP2), batch size 16 prompt
groups of 16 trajectories each (256 requests per step), 10 training steps, effective staleness 1,
`request_num_balance` routing, PSRL policy.

The question, as asked: the run is periodic -- fleet fills, drains, empties; the trainer runs two
steps back to back then waits; KV occupancy rises and falls on the same beat. What sets the period,
which of the two visible losses is worth attacking, whether any lever exists inside this policy as
it stands (not by changing staleness, the fleet shape, or the workload), and if not, what closes the
question.

| Row | span, s | why this row |
|---|---|---|
| `b16/psrl_disaggregate` | 13154.8 | the point the question was asked about |
| `b32/psrl_disaggregate` | 22005.6 | read only (standard-telemetry logs already on disk from the original sweep, not re-run), used as a prediction check at a second operating point |

## 2. The chain

1. **The admission policy reserves two batches at once, not one.** `PSRLPolicy.admit_quota`
   (`srl/policy/psrl.py:73-80`) opens every buffer up to `rollout_version + max_staleness`. With
   `max_staleness=1`, that is always two buffer ids -- the one about to be consumed and the one
   after it -- so a second batch's clock starts running before the first one is even finished.
   Measured: at `t=0`, both buffer 0 and buffer 1 open together, and the same two-buffers-at-once
   arithmetic repeats after every publish (`mechanisms.md#R1`, `evidence/H1/T1.md`).

2. **So every batch has its own absolute finishing time, and the step only cares whether that time
   has already passed.** A step is free to start the moment its own buffer's generation finishes
   (`READY`) and the previous step has ended, whichever is later. Measured directly from
   `recurrence_check.py`'s own arithmetic (admit time, generation time, and the running step-end
   clock, nothing else): the gap before each of the ten steps is `1440, 0, 1098, 0, 960, 0, 1122, 0,
   1288, 0` seconds -- every other step is ready in time, the others are not.

3. **This is not a single-step speed comparison.** Two steps in the same run can have nearly
   identical ratios of "how long this batch took to generate" to "how long the step itself took" and
   still land on opposite sides -- one waits, one does not -- because what matters is each batch's
   own absolute finishing time against the clock, not that ratio. Tested at a second batch size
   (32): steps 3 and 8 share the same ratio to two significant figures, 1.45, with opposite outcomes
   (a 293-second wait against none at all). Only the absolute-clock arithmetic reproduces both.

4. **The fleet goes idle for the same reason, not a different one.** Once the two batches the
   policy allowed in have both finished generating, there is nothing left to admit until the next
   step publishes -- the fleet is not short on capacity, it is short on anything the policy has let
   through the gate. Measured: of the 2582 seconds the fleet spends with nothing running anywhere in
   the run, only 10 seconds overlap a moment when the trainer is also waiting; the rest sits inside
   the training steps' own span, after the fleet has already emptied but before the next batch is
   allowed in.

5. **None of the three candidate fixes touches this gate.** The slow first fill is the identical
   arithmetic evaluated before any step exists -- the field that looks like a separate "warmup"
   setting never reaches this policy at all. Declaring a batch ready before all sixteen groups land
   has no state to express it in either this wrapper or the external package it is built to mirror.
   And making the weight hand-off cost something, as a stand-in for a real broadcast that is not
   free, was tested directly: the extra cost lands entirely inside the training step's own recorded
   duration, the gap pattern does not move, and the first fill does not move either -- a more
   faithful, costlier hand-off would only lengthen the run, never shorten this pattern away.

## 3. What was considered and rejected

| Candidate | what it predicted | what killed it | measured? |
|---|---|---|---|
| A single-step ratio of batch time to step time sets the pattern | two steps with similar ratios should always land the same way | two steps shared the same ratio to two significant figures with opposite outcomes | measured |
| Fleet capacity (concurrency, KV pressure) sets the pattern directly | the wait should track a concurrency or KV number bin by bin | the gap arithmetic reproduces every step from admit/finish times alone, no concurrency number enters it | measured |
| Fleet-empty time has its own, separate cause (e.g. a straggler in an already-admitted batch) | fleet-empty time should coincide with a lagging group inside an admitted batch | the dominant component (15.3% of the span) is moments with nothing admitted at all, not a straggler; and 99.6% of fleet-empty time falls outside the trainer's own wait windows | measured |
| The slow first fill is a separate, tunable "warmup" setting | a `num_warmup_batches`-style field should bound it independently | this policy's own constructor takes no such argument; the field is read by the driver but discarded before it reaches this policy | measured (source read) |
| The first fill is capacity-bound, and holding back the second batch would speed up the first | spare concurrency should be visible early in the run | concurrency hit the full combined count of both batches immediately, with no visible margin below it | measured |
| Oversampling can be tested with a new scratch policy, no edit to `srl/` needed | such a policy is buildable | buildable, yes, but it would have no real system to calibrate its threshold against, since neither this wrapper nor the package it mirrors expose one | measured (source read) |
| A costly, staggered weight hand-off would shrink the wait, not just add time | the trainer's between-step wait should fall as hand-off cost rises | it moved 16 seconds total across a 150-second range of added cost, while fleet-empty time grew instead of shrinking | measured |

## 4. What follows

This rules out every scheduling-side explanation for the pattern that does not involve the admission
gate itself, and it rules out all three named candidates as levers under this policy, this staleness,
and this fleet shape. What is left is not a scheduling question: the only way to shorten this run
without changing the workload is to let the policy look further than one step ahead, which is a
different staleness, a different question, and (per this unit's own rule) not something this
analysis claims a speedup for.

The one thing worth measuring next is whether a real PSRL deployment shows the same cadence. No real
PSRL run of this workload exists anywhere in this repository's outputs to check that against; the
`validate` experiment that would settle it is a paired real-vs-simulated run at this same operating
point, watching whether the real deployment's between-step wait share lands anywhere near the
simulated 34.0%. If it does not, that would say something about the weight-adoption simplification
(section 2, step 5) rather than about the gate itself, since this analysis already showed the gate's
own arithmetic, not the adoption timing, is what produces the pattern.

This does not change anything about the comparison between the disaggregated and colocated arms, or
about whether this workload should run at a different batch size or staleness -- those are different
operating points, each its own question, not a fix to this one.

## 5. Terms used above

| Term or symbol | means | first used at |
|---|---|---|
| batch, group | one batch is 16 prompt groups (256 requests); one group is 16 trajectories of one prompt | section 1 |
| buffer | the policy's slot for one batch's worth of reservations | chain 1 |
| `max_staleness` | the policy's bound on how many versions ahead a batch may be reserved; 1 here | chain 1 |
| publish | the end of a training step, when new weights take effect | chain 1 |
| READY | every group of a batch has finished generating | chain 2 |
| gap | seconds a step waits past the previous step's end for its own batch to be ready | chain 2 |
| L, T | one batch's own generation time; one training step's own duration | chain 3 |
| fleet-empty | no request running anywhere, whether or not something is still owed to a tool call | chain 4 |

## 6. Measured, inferred, not tested

**Measured.** The admission gate's buffer-count arithmetic and its exact reproduction of every gap
at two operating points (10 steps at batch 16, 10 steps at batch 32); the near-total disjointness of
fleet-empty time from the trainer's own wait windows; the absence of any warmup-style field reaching
this policy; the absence of a partial-ready state in this policy or the external package it wraps;
the three-point weight-load-cost sweep and its effect on every component of the span.

**Inferred.** Nothing in this report's four main sections rests on an inference beyond what is
listed as measured; the evidence files name the exact numbers behind each claim.

**Not tested.** Whether a real PSRL deployment of this workload shows the same between-step wait
share (no such run exists in this repository to compare against); whether fleet-capacity contention,
rather than the workload's own trajectory-length distribution, is what lengthens a batch's own
generation time L (noted as a separate, non-competing question in the prior report on this same row,
not reopened here since neither answer changes any of the three conclusions above).

## 7. Fidelity and session

Git head `4f92d65` (main checkout); the row's own workspace `colocate-vs-disagg` sits at `5f92d5e`.
Code fingerprint `b41d7084e89f83584de9da1e22aa2de05640041c` for every re-run and reader in this
report. Preflight passed with no blocking items. The `--row` re-run (full telemetry) took about 4
minutes and reproduced the row's recorded `span` (13154.834209247389 s) and every other gated field
(`consumed_tokens`, `consumed_groups`, `tokens_per_group`, `mean_concurrency`, `peak_concurrency`,
`preemptions`, `versions_done`, `dropped`) exactly, per the manifest written at
`/tmp/simrl_analysis/colocate-vs-disagg/periodicity/session/bundle/manifest.json`. The
`weight_load_sweep` standalone experiment's own `wlt=0.0` point reproduced the same span and the
same per-step gap sequence as the row, which is this report's second, independent fidelity check
before trusting the other two points of that sweep.

## 8. Where the span went

| | seconds | share |
|---|---|---|
| trainer training | 7246 | 55.1% |
| trainer waiting for the first batch (initial fill) | 1440 | 10.9% |
| trainer waiting between steps | 4468 | 34.0% |
| fleet running at least one request | 10572 | 80.4% |
| fleet starved (nothing admitted and unfinished) | 2009 | 15.3% |
| fleet parked (admitted work still in a tool call, nothing running) | 573 | 4.4% |

Trainer-side loss (initial fill + between-step wait) is 5909 s, 44.9% of the span. Fleet-empty time
(starved + parked, 2582 s) overlaps the trainer's own wait windows by only 10 s (0.4% of 2582 s):
these are the same loss seen from two ends, not two independent losses.

## 9. Bounds

The question asked for a bound given batch latency and step duration rather than the metrics
reference's generic, capacity-blind bounds (`span_solo_all`, `span_tail_only`), so this report uses
one built directly from the confirmed mechanism instead: **span >= initial fill + sum of the ten
steps' own training durations = 1440 + 7246 = 8686 s**, against the observed 13155 s (a ratio of
1.51). This bound holds every step's own training duration and the first fill's own duration fixed
exactly as measured, and assumes only that the between-step wait component (the gap sequence in
section 2, step 2) could be driven to zero at every step -- i.e. that every batch's own generation
happened to finish before it was needed, which this run's own batches did for half the steps and did
not for the other half. It does not assume unlimited fleet capacity (unlike `span_solo_all`): it is
silent on whether a batch's own L could have been made smaller, only on what the span would be if
each L, whatever it turns out to be, always landed in time. The residual between this bound and the
observed span is exactly the 4468 s of between-step waiting in section 8, which this report's
hypothesis tree shows cannot be removed without changing the admission gate itself (section 4).

Generic `diagnose.write` bounds (`span_solo_all`/`span_tail_only`) were attempted for this row and
are not reported: see section 12.

## 10. Fleet state

Four TP2 instances, no preemptions anywhere in the run. Mean KV occupancy across the run's ten
windows rises and falls with the same cadence as the gap sequence (e.g. window 2: `mean_kv` rises
from 0.133 to a peak of 0.219 then falls to 0.0 by the window's own end). Per-instance busy time is
close to even: instance 0 busy 10534 s, instance 1 10391 s, instance 2 10217 s, instance 3 10199 s
(a 3.2% spread). Two instances (0 and 1) run slightly past the other two at the very end (17.7 s and
13.0 s respectively) -- a tail effect of 50.5 s total against a 13155 s span, not material to any of
the four candidates this report tested. Every buffer's own `mean_staleness` sits at exactly 1.0
(`max_staleness`) in every window read, meaning every reservation sits at the staleness horizon for
the whole time it is held -- consistent with section 2's finding that two buffers are open at once,
always at the policy's own limit, never fewer.

## 11. Paired diff

Not applicable. One row, no reference arm.

## 12. Stops, failures and not established

No fidelity failure: the `--row` re-run and the `weight_load_sweep` baseline point both reproduced
the row exactly. No `invalid` node in the tree; `decide` returned `converged` after round 1.

A `diagnose_row.py` standalone script was written to get `diagnose.write`'s generic sections
(`span_solo_all`, `span_tail_only`, `binding_decompositions`) by re-running the row a second time
in-process. It completed its own re-run (confirmed: the full set of telemetry streams for all ten
steps was written to `/tmp/simrl_analysis/colocate-vs-disagg/periodicity/diag_trace/`), but the
surrounding `timeout 400` wrapper appears to have ended the process before `diagnose.write`'s own
reconstruction and figure-drawing finished (no `diagnosis.json` was written, and the wrapping shell
pipe reported the downstream `tail`'s exit code rather than the Python process's own, so the exact
failure mode is not confirmed). This was not retried with a longer budget: section 9's bound,
derived directly from the confirmed gate mechanism, answers what the question actually asked more
precisely than the generic bounds would have, and nothing else in this report depends on the
missing sections.

What this diagnosis does not show: whether a real PSRL deployment reproduces this cadence (no such
run exists to compare against); whether fleet-capacity contention or the workload's own
trajectory-length distribution is the larger driver of a batch's own generation time L (both are
consistent with everything measured here, and neither changes any of the three conclusions, since
every confirmed hypothesis in this tree holds regardless of what sets L's value -- only how the gate
*uses* L once it is known). Single workload, single seed, single staleness value; every finding above
is about this operating point, read together with one prediction check at batch size 32.

## 13. Appendix: zooms, the tree, evidence pointers

No zooms were run: every test in this tree was a reader against an existing or freshly-built
standard/full-telemetry trace, a direct source read, or a standalone config-field sweep, none of
which needed a mid-run breakpoint.

| Test | bundle / trace | tool | fidelity |
|---|---|---|---|
| H1/T1, H2/T1, H3/T1 | `psrl_disaggregate_b32/logs` (standard, from the original sweep) and this row's own full-telemetry bundle | reader: `recurrence_check.py`, `batch_speed.py` | b32 is read only, not re-run; this row's bundle passed `--row`'s own fidelity gate |
| H4/T1, H5/T1 | this row's own bundle | reader: `fleet_zero.py`, `idle_breakdown.py` | as above |
| H6/T1, H8/T1, H9/T1 | none (direct source read) | reader: code | n/a |
| H7/T1 | this row's own `brief.json` | reader: brief | as above |
| H10/T1, H11/T1 | fresh standalone runs, `weight_load_time` in `{0, 50, 200}` s | `tool: new experiment weight_load_sweep` | `wlt=0.0` point reproduced the row's span and gap sequence exactly |
| H12/T1, H13/T1 | none (synthesis of sibling conclusions) | reader: summary | n/a |

`python workflow/analysis/scripts/hypotheses.py render --file outputs/analysis/periodicity/b16_psrl_disaggregate/hypotheses.json`
renders the full tree (13 hypotheses, 6 questions, `converged`). Observations `O1`-`O9` are in
`outputs/analysis/periodicity/b16_psrl_disaggregate/observations.json`; verdicts: `O1` through `O6`,
`O8`, `O9` explained, `O7` (instance-imbalance, unasked) left unexplained -- not material to any of
the three questions asked. Evidence files: `outputs/analysis/periodicity/b16_psrl_disaggregate/evidence/H{1-13}/T1.md`.
Round file: `outputs/analysis/periodicity/b16_psrl_disaggregate/rounds/round_1.md`. Mechanisms:
`outputs/analysis/periodicity/b16_psrl_disaggregate/mechanisms.md` (R1-R5, plus an R1-vs-R3 table).
Scratch scripts written for this analysis, all under
`workflow/analysis/experiments/standalone/` in workspace `colocate-vs-disagg`:
`weight_load_sweep.py` (new), `diagnose_row.py` (new, incomplete run, see above); copied in from the
prior report's own scratch directory and reused unchanged: `idle_breakdown.py`, `recurrence_check.py`,
`straggler_stats.py`, `batch_speed.py`, `pairing_stats.py`, `fleet_zero.py`, `pairing_null.py`,
`batch_content.py`, `fleet_after_admit.py`, `pairing_variants.py`.
