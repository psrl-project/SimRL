# Diagnosis report: why the PSRL disaggregated arm runs its training steps in pairs

Written by the caller from the analysis agent's evidence, before `reference/report.md` had the
shape this file follows. The evidence is under
`/tmp/simrl_analysis/colocate-vs-disagg/pairing/` and in the scratch readers under
`workflow/analysis/experiments/standalone/`.

**In one paragraph.** A new batch of work may only be handed to the rollout fleet once the previous
training step has finished and its weights have been published, so from the fleet's point of view it
always starts one step late. That would be harmless if a batch could be generated in less than one
step, but here generating a batch takes roughly twice as long as a step. The fleet therefore
finishes the two batches it was allowed to hold, the trainer trains them back to back, and then
everyone waits for the next batch: a pair of steps, a gap of about one step, a pair of steps. The
run spends about a third of its wall clock with the trainer waiting, and a sixth with the fleet
empty and nothing admissible to give it. Neither is a scheduling mistake. It cannot be removed
without letting the trainer look further ahead than one step, which changes the system being
modelled rather than the simulation of it.

## 1. What was diagnosed

Experiment `colocate_vs_disagg_9b_psrl`, point `b16/psrl_disaggregate`, driver
`workflow/validate/experiments/colocate_vs_disaggregate_9b.py`, code fingerprint `b41d7084` in
workspace `colocate-vs-disagg`. Ten training steps over 13,155 s of simulated time.

Workload in one line: Qwen3.5-9B on the SkyRL SWE-Gym agentic trace, rollout on 4 instances of TP2
(8 GPUs) and training on 8 GPUs at TP2/PP1/CP2, batch size 16 prompt groups of 16 trajectories
(256 requests per step), ten versions, effective staleness 1, `request_num_balance` routing.

The question, as asked: why do the training blocks come in pairs, and is there a way to stop it?

| Row | span, s | why this row |
|---|---|---|
| `b16/psrl_disaggregate` | 13155 | the point the question was asked about |
| `b32`, `b64` (same arm) | 18803, 38685 | does batch size change the pattern |
| `b16` (colocate arm) | 9813 | the same policy with a trainer that needs no fleet handoff |

## 2. The chain

1. **The buffer holds two batches, and the second of them cannot start until a step ends.** The
   policy grants admission only into buffer slots up to the current rollout version plus one, and
   the rollout version is bumped only when a finished step publishes its weights. Measured: the
   admission quota is 512 requests (two batches) at the start, falls to 0 as those slots fill, and
   comes back only at the instant a step ends, always as 256 requests, one batch
   (`base/quota_log.json`).

2. **So each batch is generated with exactly one step of lead.** Batch 2 is admitted at the end of
   step 1 and consumed at the start of step 3; batch 3 is admitted at the end of step 2 and consumed
   at the start of step 4. Measured: the first reserved time of each buffer equals the end of the
   step two before the one that consumes it (`buffer.jsonl`, and `recurrence_check.py`).

3. **One step is not enough to generate a batch.** A batch's latency from admission to ready is
   1269 to 2016 s across the run; a step lasts 571 to 824 s. The shortest batch is longer than the
   longest step, so the lead is always short. Measured: batch start and ready times in
   `buffer.jsonl`, step durations in `train.jsonl`.

4. **The trainer takes the two batches it has, then has nothing.** Step 2 finds batch 2 ready
   because it was admitted at the end of step 1 and step 1 was long; step 3 has to wait for batch 3.
   Measured: the gap sequence is 0, 1098, 0, 960, 0, 1122, 0, 1288, 0 s, and the waits are the
   excess of a batch's latency over one step (`train.jsonl`).

5. **The fleet is empty at the tail of every no-wait step, not during the waits.** Once both
   admissible slots are filled and the second batch is ready, there is nothing left to run until a
   step publishes. Measured: 2009 s of the 13,155 (15.3%) with no request running and no admitted
   group unfinished; 573 s more (4.4%) with every unfinished group parked in a tool call
   (`idle_breakdown.py`, `fleet_zero.py`). During the trainer's waits the fleet is idle for only
   9 s.

## 3. What was considered and rejected

| Candidate | what it predicted | what killed it | measured? |
|---|---|---|---|
| The simulator admits too late; admitting on consume would fix it | the quota is nonzero at a step start, just unused | the quota is 0 at all ten consumptions, with `train_version == rollout_version` (`consume_quota.json`) | measured |
| The dataset-side ingress credit throttles the fleet | more staged work changes the gaps | with the credit raised to 12 batches and 2560 requests held by the router, the gaps differ by seconds (`credits` variant) | measured |
| Batches arrive in bursts because groups finish together | a wide spread of group completions would show it | within a batch, median group completion is +1246 s and the slowest +1922 s; trimming the slowest four would save 111 to 279 s against gaps of 960 to 1288 s | measured |
| Batch size is the lever | larger batches change the ratio | b32 removes the strictness but not the loss (trainer waits 36.4% of the span); b64 is strict again (42.0%) | measured |
| The pattern is a coincidence of one latency draw | random latencies would break the alternation | resampling the arm's own step and batch durations keeps strict alternation over steps 3 to 10 with probability 0.065 to 0.074 from the whole pool, and 0.988 when drawn from the waited-on and not-waited pools separately | measured |
| The parity asymmetry comes from load: a waited-on batch's tail overlaps the next batch's body | its decode should be slower | waited-on batches decode at 25 to 30 tok/s against 36 to 40 for the others, with the overlap load visible in the instance streams | measured, but not isolated |

## 4. What follows

- **Ruled out:** admission timing, eager admission, dataset-side credits, straggler trimming and
  batch size. None of them moves the pattern; the gate is the policy's own arithmetic.
- **What would test what is left:** raise effective staleness, which lengthens the lookahead. At
  staleness 2 the same point takes 12,114 s instead of 13,155 (7.9% less), the between-step waits
  fall from 4,468 to 2,843 s, and the pattern becomes triples rather than pairs. A closed form says
  the waits vanish at staleness 3, which is a prediction, not a measurement.
- **What it does not change:** the comparison this point belongs to. Both arms sit behind the same
  gate and both lose the same kind of time; the colocate arm's steps are simply fast enough that the
  pattern never locks. Changing staleness changes the modelled system, so it is a different point,
  not a fix to this one.

## 5. Terms used above

| Term or symbol | means | first used at |
|---|---|---|
| batch, group | one batch is 16 prompt groups, one group is 16 trajectories of one prompt (256 requests) | section 1 |
| buffer, slot | the policy's admission places a group into a buffer entry; one buffer holds one batch | chain 1 |
| publish | the end of a training step, when the new weights become the rollout version | chain 1 |
| ready | every group of a batch has finished generating | chain 3 |
| batch latency (L) | seconds from a batch's admission to its becoming ready | chain 3 |
| step duration (T) | seconds one training step takes, publish included | chain 3 |
| fleet | the four rollout instances together | chain 5 |
| starved | no request running and no admitted group unfinished | chain 5 |
| parked | no request running, but some admitted group is in a tool call | chain 5 |

## 6. Measured, inferred, not tested

**Measured.** The admission quota between publishes; the zero quota at every consume; the admission
instant of every batch; every batch's latency and every step's duration; the gap sequence; the fleet
idle split; the behaviour of the credits, consume-probe and staleness-2 variants; the resampling
probability.

**Inferred.** That the parity asymmetry in latency comes from a waited-on batch's tail sharing the
fleet with the next batch's body. The correlation is measured; the causation was not isolated,
because no run with a load-independent decode cost was made.

**Not tested.** Staleness 3. Whether a real PSRL deployment shows the same cadence: no PSRL run of
this workload exists in `outputs/`, and the only real run nearby is verl, which waits 1061 to 1933 s
before every step and says nothing about the pairing.

## 7. Fidelity and session

The `base` variant re-ran the point through the experiment's own `build` and reproduced all ten step
starts and ends to the second; `credits` and `consume_probe` did the same. No fidelity failure. The
staleness-2 variant is a different point by construction.

## 8. Where the span went

| | seconds | share |
|---|---|---|
| trainer training | 7246 | 55.1% |
| trainer waiting for the first batch | 1440 | 10.9% |
| trainer waiting between steps | 4468 | 34.0% |
| fleet running at least one request | 10572 | 80.4% |
| fleet starved | 2009 | 15.3% |
| fleet parked in tool calls | 573 | 4.4% |

Trainer and fleet losses do not overlap: the fleet is idle for 9 s during the 4,468 s of
between-step waiting.

## 9. Bounds

Not applicable. This diagnosis makes no headroom claim.

## 10. Fleet state

Four instances of TP2, no preemptions, no interruptions, mean KV occupancy 0.50. The contiguous
fleet-empty windows at the tail of the no-wait steps are 318, 284, 176, 577 and 615 s.

## 11. Paired diff

Not applicable. One arm.

## 12. Stops, failures and not established

No failed fidelity compare, no timeout. Not established: staleness 3; the load-versus-latency
causation; whether the cadence is faithful to the real system, since no real PSRL run exists to
compare against. The simulator does differ from the real system in ways that would make admission
less synchronised there: all instances adopt weights at one instant, and there is no tool or docker
concurrency cap.

## 13. Appendix: zooms, the tree, evidence pointers

No zooms. No hypothesis tree: this was a direct diagnosis from the recorded streams plus controlled
variants, not a `prepare.py` session.

Readers written for it, all read-only, under `workflow/analysis/experiments/standalone/`:
`pairing_stats`, `recurrence_check`, `straggler_stats`, `batch_content`, `batch_speed`, `fleet_zero`,
`fleet_after_admit`, `idle_breakdown`. Runner: `pairing_variants.py` (variants `base`, `credits`,
`consume_probe`, `s2`). Null model: `pairing_null.py`. Run outputs, including `quota_log.json` and
`consume_quota.json`, are under `/tmp/simrl_analysis/colocate-vs-disagg/pairing/`.
