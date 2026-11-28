# Why the PSRL disaggregated run pauses every other step, and what happens when the admission window is widened

The run pauses every other step because the system that supplies freshly generated training data
keeps only two batches' worth of admission slots open at once, and refilling one of those slots with
256 new responses consistently takes longer than one training step's own compute. So every other
step, training finishes before the next batch is ready and sits idle waiting for it; on the steps in
between, the data was already sitting ready before training even asked, so there is no wait at all.
This is a designed cost of a narrow, two-slot pipeline running against a data-generation step that is
a little too slow for it, not a bug, and it is fully explained: nearly half the run's wall-clock time
(44.9%) is this wait, with nothing left unaccounted for. Opening a third slot was tested directly, and
it did not work the way any of three competing explanations predicted -- every individual batch
actually took about three-fifths longer to fill, not faster -- yet the run still finished a little
sooner overall (wait down about a seventh, span down about a thirteenth), for reasons that have
nothing to do with slots filling faster. That improvement is real but not backed by a dependable
mechanism, so it is left open for `validate` to test, not claimed here as a fix.

## 1. What was diagnosed

Experiment `colocate_vs_disagg_9b_psrl`, row `b16/psrl_disaggregate`, re-run through `prepare.py
--row` with full telemetry in workspace `colocate-vs-disagg` (git head `5f92d5e` there, pinned
fingerprint `b41d7084e89f83584de9da1e22aa2de05640041c`). Qwen3.5-9B on the real SkyRL SWE-Gym agentic
trace, rollout on 4 instances of TP2 (8 GPUs), training on 8 GPUs, batch size 16 prompt groups of 16
trajectories each (256 requests per step), 10 training steps, `max_staleness=1`,
`request_num_balance` routing, PSRL policy.

The question, as asked: why does the run show this periodic pattern -- the rollout fleet fills,
drains and goes empty on the same beat as the trainer running two steps and then waiting -- and can
the pattern be avoided to improve performance?

This is an independent re-analysis of the same row an earlier report already covered
(`2026-11-24-periodic-pattern.md`), run through a redesigned process that excavates every answerable
fact from existing artifacts before any question is allowed onto a hypothesis tree, with no access to
that earlier report or its tree while excavating. It reproduces the earlier report's mechanism
independently and goes one step further: the earlier report named raising the admission window as
the one untested lever and stopped there; this report tests it.

| Row | span, s | why this row |
|---|---|---|
| `b16/psrl_disaggregate` (staleness=1) | 13154.834 | the point the question was asked about; bit-identical control re-run reproduces the stored row's span, `train_s_total` and every one of its ten per-step waits exactly |
| same point, `staleness=2`, standalone re-run | 12119.746 | the one lever this analysis tested; not a `validate`-gated comparison |

## 2. The chain

1. **The admission policy keeps exactly two batches' worth of buffers open at once.** PSRL's
   admission window is `max_staleness+1` buffers, each needing all 256 of a batch's responses before
   it is ready (`srl/policy/psrl.py:admit_quota`). With `max_staleness=1` that is two buffers,
   confirmed directly: at staleness=2 the run reaches three concurrently open buffers (e.g. three IDs
   open at once at t=11467.93s), while the staleness=1 run never exceeds two.

2. **A fresh buffer at this window width takes longer to fill than one training step takes to run.**
   The four buffers the trainer ends up waiting on take 1706-2016 seconds from opening to full, 2.3 to
   2.8 times the 705-824-second active duration of the step that opens each one. The buffers in
   between are already full before the step ahead of them even ends. That is the whole mechanism:
   every other step the data beat the trainer, and every other step it did not.

3. **This accounts for the entire span, not just part of it.** Trainer wait (5908.6s, 44.9%),
   gradient-step compute (5454.2s, 41.5%), activation recompute (1767.1s, 13.4%) and weight sync
   (25.0s, 0.2%) sum to the measured 13154.8-second span exactly, with a residual of zero. The fleet
   going idle is the same mechanism seen from the rollout side, not a second cause: of the 2582.4
   seconds the fleet spends with nothing running, 93.7% falls inside the trainer's own compute phase
   (where a drained fleet is simply waiting for the next publish), not inside the trainer's wait phase
   (only 0.17% overlaps there).

4. **Widening the window to three buffers was tested directly, with a matched control, and none of
   three competing predictions held.** One candidate said the wait would nearly disappear; one said it
   would not change, just shift to a three-step period with buffer fill time essentially unchanged;
   one said it would partially shrink, with fill time shortening less than proportionally to the extra
   concurrency. The measured wait share at staleness=2, 41.6% of a 12119.7-second span, falls outside
   the first and third predictions and inside the second's numeric band, but the second's other two
   clauses -- a clean three-step pattern, and fill time staying flat -- are both wrong: the pattern is
   irregular (7 of 10 steps wait, in runs of consecutive waits, not a repeating period of any width),
   and every single fresh buffer at staleness=2 took longer to fill than every single one at
   staleness=1, averaging 57% longer. No prediction anticipated fill time getting worse.

5. **The net effect is real -- span fell 7.9%, wait fell 14.6% in seconds -- but it comes from two
   side effects, not from slots filling faster.** The wait that remains is spread across more,
   smaller pauses (7 waiting steps averaging 601 seconds each, excluding the shared startup wait)
   instead of fewer, larger ones (5 steps averaging 1117 seconds), and PSRL's own greedy
   buffer-assignment logic happened to place a different specific mix of prompt groups into each
   buffer under the wider window, which shaved 2.4% off the training computation itself as an
   incidental consequence, not because training got cheaper by design.

## 3. What was considered and rejected

| Candidate | what it predicted | what killed it | measured? |
|---|---|---|---|
| Widening the admission window removes most of the wait (full relief) | wait share falls to roughly 15% or below, pattern disappears | wait share stayed at 41.6% of a shorter span (93% of the original), and 7 of 10 steps still wait | measured |
| Widening the window changes nothing but the period (no relief, relabelled) | wait share stays 35-55%, pattern becomes a clean three-step repeat, fill time essentially unchanged | the wait-share number did land in this band, but the pattern is irregular, not a clean period of any width, and fill time rose 57% instead of staying flat | measured |
| Widening the window partially relieves the wait | wait share lands at 25-35%, pattern is irregular, fill time shortens less than proportionally to the extra concurrency | wait share landed at 41.6%, just outside this band; fill time did not shorten at all, it grew | measured |
| The colocated arm of the same sweep shows the pattern can be avoided by lending GPUs between pools | colocate should show a smaller wait share | colocate's trainer-inactive share is larger, not smaller, at every batch size (65.1% vs 44.9% at b16) -- though its total span is shorter, a different point entirely, not an absence of this mechanism | measured (and corrected -- see section 12) |
| KV/memory capacity paces the buffer fill, not the admission gate | wait should track a KV occupancy number | peak KV occupancy across the whole run is 0.336, below the brief's own 0.5 low-pressure threshold on every instance; nothing about capacity enters the gap arithmetic | measured |
| A separate `num_warmup_batches` knob could shorten the initial fill independently of `max_staleness` | the field should bound the first fill on its own | the field is read only by the verl policy's ingress formula; PSRL's own ingress window is `(staleness+1)*batch_size` regardless of its value | measured (source read) |

## 4. What follows

This rules out every account of the periodic pattern that does not run through the two-buffer
admission window, and it rules out the "slots fill faster" mechanism every candidate explanation for
widening that window assumed. What is left standing is a measured, modest net improvement (span
-7.9%) whose cause -- the wait being redistributed into smaller pieces, plus an incidental reshuffling
of which prompt groups land in each training step -- was not anticipated by any hypothesis and was not
designed to be a lever by anyone.

The experiment that would test what is left is a `validate`-gated sweep of `staleness` at this same
operating point (arm=disaggregate, this batch size, this workload, every other field fixed), run
through `validate`'s own fidelity and comparison machinery rather than a 10-minute-capped standalone
script, checked at more than one batch size, and specifically asking whether this report's 7.9%
span improvement survives being measured properly -- and whether it would survive an experiment
that holds the buffer-assignment order fixed while only varying the window width, which would show
how much of the effect is the incidental reshuffling rather than anything about admission concurrency.
A result below "survives" falsifies treating this as a real lever; a result that holds up across more
than one point would be the first evidence that it is one.

This does not change anything about the disaggregated-versus-colocated comparison at this point in
the sweep, or about whether this workload should run at a different batch size: those are different
operating points, each a question of their own, not a fix to this one.

## 5. Terms used above

| Term or symbol | means | first used at |
|---|---|---|
| batch, group | one batch is 16 prompt groups (256 requests); one group is 16 trajectories of one prompt | section 1 |
| buffer | PSRL's slot for one batch's worth of reservations | chain 1 |
| `max_staleness` | the policy's bound on how many versions ahead a batch may be reserved; 1 at the original point, 2 at the tested lever | chain 1 |
| admission window | the number of buffers concurrently open, `max_staleness+1` | chain 1 |
| publish | the end of a training step, when new weights take effect and the rollout version advances | chain 1 |
| fresh buffer | a buffer opened at a publish, still filling | chain 2 |
| trainer wait | seconds a step waits past the previous step's end for its own buffer to become full | chain 2 |
| span | total simulated wall-clock time of the run | section 1 |

## 6. Measured, inferred, not tested

**Measured.** The admission window's buffer count at both staleness values, directly from the buffer
stream; the fresh-buffer fill-time ranges at both settings; the exact apportionment of the span into
wait, compute, recompute and sync, with a zero residual; the near-total disjointness of fleet-idle
time from the trainer's own wait windows; the absence of a usable `num_warmup_batches` knob in this
policy; the staleness=2 experiment's own wait share, pattern and fill times against a bit-identical
control; the redistribution of wait into more, smaller pauses; the incidental change in which prompt
groups compose each training step and its small effect on training compute.

**Inferred.** That the fleet being throughput-saturated most of the time is why a modest 4.7% rise in
average concurrency produced a disproportionate 57% rise in the slowest buffer's fill time, rather
than a proportionate one -- consistent with, but not independently isolated from, the saturation flag
already visible in the rollout step stream.

**Not tested.** Whether the measured net improvement generalizes to other batch sizes, workloads, or
a third staleness value; the precise split of that improvement between concurrency dilution and
incidental buffer recomposition, which would need an experiment holding buffer-assignment order fixed
while only varying window width; whether colocate's shorter span at every batch size (section 12) is a
durable advantage once its own costs are examined, which this analysis did not attempt.

## 7. Fidelity and session

Git head `bd85494` (main checkout). Bundle workspace `colocate-vs-disagg`, pinned at that
workspace's own git head `5f92d5e`, fingerprint `b41d7084e89f83584de9da1e22aa2de05640041c`.

The original analysis bundle under `/tmp` was deleted between sessions (an expected risk of using a
non-durable scratch location) and could not be rebuilt: `prepare.py --row` refuses because this
row's driver runs at `standard` telemetry while the re-run path requires `full`, and no config
currently injects `full` for a row re-run. Every fact that had pointed into the deleted bundle was
re-derived from the row's own durable standard-telemetry logs under
`outputs/simulate/colocate_vs_disagg_9b_psrl/psrl_disaggregate_b16/logs/` and from
`summary.json`'s gated fields; re-derivation reproduced the deleted bundle's own numbers (span to the
last recorded digit, all ten observations) and corrected three readings that excavation had gotten
wrong the first time (section 12). The hypothesis contract was updated so a later analysis saves each
fact's evidence under its own durable directory as it goes, rather than pointing at a bundle that may
not outlive the session.

The `staleness_lever_b16_disaggregate` standalone experiment's staleness=1 control reproduced the
stored row's span (13154.834209247389s), `train_s_total` (7246.261789283101s), mean fleet-running
count (134.2248970666755) and all ten per-step waits bit-for-bit, confirming the fresh run is the
same point as the original bundle despite the deleted intermediate artifact. No fidelity failure
anywhere in this analysis; no `invalid` node in the tree; `decide` returned `converged` after round 2.

## 8. Where the span went

| | seconds | share |
|---|---|---|
| trainer training (recompute + compute + sync) | 7246.3 | 55.1% |
| trainer waiting between steps | 5908.6 | 44.9% |
| fleet running at least one request | 10572.4 | 80.4% |
| fleet starved (nothing admitted and unfinished) | 2009.0 | 15.3% |
| fleet parked (admitted work in a tool call or waiting for a slot) | 573.4 | 4.4% |

Trainer wait (5908.6s, 44.9%) and fleet-idle time (2582.4s, 19.6%) are not two independent losses:
93.7% of fleet-idle time falls inside the trainer's own compute phase, and only 0.17% of the trainer's
wait coincides with an empty fleet.

## 9. Bounds

No capacity-blind bound (`span_solo_all`) was built or is reported: the confirmed mechanism already
gives an exact accounting with a zero residual (section 8), so a generic bound would add nothing a
reader could act on. The staleness-lever experiment is itself the bound that matters here: it shows
the span at the next-wider admission setting directly (12119.746s against 13154.834s, a 7.9%
reduction), rather than a theoretical ceiling, and section 4 explains why that number should not yet
be trusted as a repeatable lever.

## 10. Fleet state

Four instances, no preemptions in either run. Peak KV occupancy across the whole staleness=1 run is
0.336 (instance 0), with every instance's mean at 0.126 and none reaching the brief's own `kv_low`
threshold of 0.5 -- capacity was never the constraint. Per-instance busy time at staleness=1 is close
to even (10534.1s to 10199.3s, a 3.2% spread), explained by the router's request-count balancing
strategy sending a count-equal but not necessarily length-equal mix of trajectories to each instance,
not by any routing defect. The run's tail effect (50.5 seconds total, instances 0 and 1 finishing
last) is an ordinary consequence of per-trajectory completion-time variance, not a structural
imbalance.

At staleness=2 the fleet's own time-weighted mean running-request count rose only 4.7% (134.2 to
140.5) relative to staleness=1, a modest change that nonetheless coincided with a 57% rise in the
slowest buffer's fill time -- consistent with the fleet running near its own throughput ceiling most
of the time, where a small rise in average occupancy can disproportionately lengthen a tail statistic
rather than the mean.

## 11. Paired diff

| Component | staleness=1 | staleness=2 | change |
|---|---|---|---|
| Span | 13154.834s | 12119.746s | -1035.089s (-7.9%) |
| Trainer wait total | 5908.572s | 5047.443s | -861.129s (-14.6%) |
| Trainer wait, excluding shared startup | 4468.178s over 4 steps (mean 1117.0s) | 3607.049s over 6 steps (mean 601.2s) | more, smaller waits; -46% mean per occurrence |
| Training compute total | 7246.262s | 7072.303s | -173.959s (-2.4%), from incidental buffer recomposition, not a cost-model change |
| Fresh-buffer fill time (range, excluding the never-reserved and startup buffers) | 1268.5-2016.2s (8 buffers) | 2045.4-3147.9s (7 buffers) | +57.1% mean, every staleness=2 buffer slower than every staleness=1 buffer |
| Concurrently open buffers (max) | 2 | 3 | the window did widen as configured |
| Mean fleet running-request count | 134.225 | 140.548 | +4.7% |

This is the section that explains the 7.9% span reduction: it is not a faster-filling-buffer story
(every individual buffer got slower), it is a redistribution-of-waiting-and-work story.

## 12. Stops, failures and not established

No fidelity failure, no `invalid` node, no timeout (the standalone experiment's two concurrent runs
finished in 282 seconds against a 600-second cap per side). `decide` returned `converged` after round
2; Q1, the only root question, was closed with `close-question` rather than answered, because all
three pre-registered hypotheses were refuted and no further hypothesis was judged likely to resolve
it without a differently designed experiment (one holding buffer-assignment order fixed while varying
window width).

**A correction made during this analysis, disclosed in full.** Excavation's first pass, before the
bundle was lost and durable logs had to be used instead, misread three facts. The error with the
largest consequence: it concluded that the sweep's colocate arm showed a *larger* wait share and used
that to rule out "lending GPUs between the rollout and training pools" as a lever. Re-derivation from
durable logs shows the opposite span relationship: colocate's trainer-inactive share is indeed larger
at every batch size (65.1% vs 44.9% at b16), but colocate's total span is *shorter* at every batch
size (17.8%, 13.0% and 21.4% shorter at b16/b32/b64), because colocate's inactive time is shared GPUs
generating rollout data, not idle GPUs. This does not make colocate a validated win here -- that
comparison, and whatever costs colocate carries that disaggregate does not, were not re-examined
beyond this one corrected fact, and establishing a speedup is `validate`'s job. It is named here so a
reader does not carry the wrong mechanism forward. Two smaller corrections (a batch-size-uniformity
reading, and a router queue-peak explanation) are recorded in `rounds/round_1.md`'s "Evidence repair"
section and in `hypotheses.json`'s erratum notes on H1, H2 and H3; neither changes this report's
conclusions, since the frozen hypotheses they touched were judged on the fresh staleness=2 experiment's
own numbers, not on the corrected readings.

What this diagnosis does not show: whether the measured 7.9% improvement generalizes past this one
point (section 6); the exact split between concurrency dilution and incidental recomposition; whether
a third staleness value continues or reverses the trend. Single workload, single seed, two staleness
values at one batch size.

## 13. Appendix: zooms, the tree, evidence pointers

No zooms, no probes: every excavation fact and every test in this tree came from reading source, from
the row's own durable streams via new scratch readers, or from a self-contained standalone experiment
that reruns the point at a different config field (staleness is fixed at build time, so no zoom on a
frozen bundle could ever change it).

`python workflow/analysis/scripts/hypotheses.py render --file
outputs/analysis/periodicity-v2/b16_psrl_disaggregate/hypotheses.json` renders the full tree (1 root
question, 3 hypotheses, `converged`, Q1 closed unresolved). The dossier
(`outputs/analysis/periodicity-v2/b16_psrl_disaggregate/dossier.md`, 17 facts and 1 residual, clean
under `dossier.py check`) carries every fact cited above with its own pointer. Observations `O1`-`O10`
are in `observations.json`; all ten are verdict `explained`. Round files:
`rounds/round_1.md` (excavation, the post-wipe evidence repair) and `rounds/round_2.md` (judging
H1/H2/H3 against the staleness experiment, closing Q1, the full Answers section this report's
sections 1-4 are built from). Evidence: `evidence/H1/T1.md`, `H2/T1.md`, `H3/T1.md` (all three read
one shared experiment). Mechanisms: `mechanisms.md` (R1 the PSRL admission gate, R4 the rollout cost
model with no notion of buffers or staleness).

Scratch scripts, all under `outputs/analysis/periodicity-v2/b16_psrl_disaggregate/excavation/`:
`exc1_train_cycle.py` through `exc9_publish_events.py` (round 1, re-run against durable logs after
the bundle was lost), plus `round2/exr1_batch_composition.py` and `round2/exr2_inflight.py` (round 2).
The standalone experiment:
`workflow/analysis/experiments/standalone/staleness_lever_b16_disaggregate.py`, durable outputs under
`outputs/analysis/periodicity-v2/b16_psrl_disaggregate/experiment/staleness_lever/{s1,s2}/`.

This is an independent re-run of the same question `2026-11-24-periodic-pattern.md` and
`2026-11-24-psrl-paired-training-steps.md` answered; its mechanism (sections 1-3) matches those
reports' without having read them, and it extends the question those reports left open -- whether
widening the admission window is a usable lever -- to a tested, refuted-as-expected, partially
surprising answer.
