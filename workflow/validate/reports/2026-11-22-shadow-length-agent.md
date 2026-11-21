# Does a turn-length estimate beat ThunderAgent-original's fixed buffer?

Two designs were built and measured on the 9B SWE-Gym deployment. Neither beats the incumbent.
This file records what was tried, what the numbers were, and the two ways the first attempts were
wrong — because both were measured before they were understood.

## 1. Question and change

`thunder_agent_original` charges every active session a flat `buffer_per_session`. The 2026-11-20
sweep showed that constant is the scheduler's dominant parameter on this deployment: 100 gives
57,607 s, 3,072 gives 32,185 s (1.79x), and everything above 4,096 drifts the consumed set by more
than the 1% gate.

The question here: if a scheduler knows how long each turn will generate, can it beat that —
specifically, can it reach the same operating point **without the constant being tuned**?

`shadow_length_agent` is that scheduler. `SessionInfo.remaining_gen` carries the workload plan's own
number for a session's current turn, taken from the trajectory rather than predicted. Three designs
were tried in sequence; the first two are recorded because their failures are informative.

## 2. Session

- All comparisons are same-commit within a batch. The oracle-reserve batch ran on `fcb171b` and its
  attribution arms on `5613114`; the band batches ran on `d416aa3`. The `original` arm reproduces
  32,184.8 s against the 2026-11-20 sweep's 32,185 s, with mean KV 0.808 against 0.808 and 50
  preemptions against 50, so the baseline is pinned across all of them.
- Point: 9B SWE-Gym, batch 64 × 16, 10 versions, 4 instances, KV 4,159,473 tokens per instance,
  trace `keepctx10_20261112_141654`, tick 5,000 ms.
- Driver: `workflow/validate/experiments/shadow_length_agent.py`. Data: `outputs/simulate/shadow_length_agent*`,
  `outputs/simulate/shadow_band*`.

## 3. Design 1: reserve = the plan's length (an oracle)

This priced every session by its remaining generation at **every** decision, admission included.
It is an oracle under any real information model, and it was measured only to bound what the
information could be worth.

| arm | span (s) | vs original | hit | drift | mean KV | preempt |
|---|---:|---:|---:|---:|---:|---:|
| watermark (w=0.9, buffer 3072) | 30,210.8 | 1.065x | 92.9% | +1.29% (fails) | 0.717 | 3 |
| shadow (w=0.9, λ=1, buffer 1024, footprint order) | 30,461.4 | 1.057x | 92.7% | +0.64% | 0.725 | 6 |
| original | 32,184.8 | 1.000x | 92.0% | 0 | 0.808 | 50 |
| shadow, size order | 32,600.7 | 0.987x | 92.8% | +0.38% | 0.740 | 0 |
| buffer 0, no reserve | 35,473.8 | 0.907x | 86.5% | -0.85% | 0.873 | 389 |

**The win is the level, not the estimate.** Interpolating each arm onto the already-swept
(buffer, span, KV) curve from 2026-11-20: the watermark arm's KV implies an equivalent buffer of
about 5,530 and predicts 30,100 s against 30,211 measured (0.4% off); the shadow arm's implies 5,296
and predicts 30,222 against 30,461 (0.8% off). So "state the level as a watermark" is a re-spelling
of "use a bigger buffer", which the sweep already knew was faster and already knew drifted past the
gate.

The one arm that is **not** explained by its level is the ordering ablation: holding reserve and
watermark fixed and ordering candidates by final footprint instead of current size is 7.0% faster
(30,461 against 32,601) at a *lower* mean KV. A constant reserve cannot express that ordering, which
makes it the only channel this information uniquely opens — in this design.

## 4. Design 2: two occupancy thresholds (the realistic information model)

A serving stack can predict a turn's length only once that turn starts: the request's full context
is what the model is asked about. Nothing is known before admission. That asymmetry is what makes
two thresholds natural — admit below a low one, hold above a high one.

Two implementation errors were found and fixed before the numbers below, and both had been measured
first:

- **Reading held blocks as occupancy.** `InstanceCapacity.used_tokens` counts held blocks only, so a
  parked session's cached prefix looks like free room. The band over-admitted into space the parked
  sessions were about to reclaim: hit rate 92.0% → 71.6%, preemptions 50 → 1,280, span 0.68x.
  Occupancy is now the demand-side sum the incumbent uses — every attached session at its context
  plus the shadow of running turns, less the prefix credit — expressed as a fraction of the pool.
- **Gating tool returns at the low threshold.** The pool sits above it while work runs, so every
  return was refused and the sessions that would have freed room were the ones held. Returns are
  gated at the high threshold instead (their context is exact, so the low threshold's uncertainty
  argument does not apply), and gating stays a knob that is off by default.

With the fixed occupancy estimate, best of eight calibrations:

| arm | admit_below / hang_above | span (s) | vs original | hit | mean KV | preempt |
|---|---|---:|---:|---:|---:|---:|
| original | — | 32,184.8 | 1.000x | 92.0% | 0.808 | 50 |
| band, context order | 0.6 / 0.9 | 33,240.0 | 0.968x | 90.4% | 0.704 | 137 |
| band, shadow order | 0.6 / 0.9 | 38,293.6 | 0.840x | 82.6% | 0.751 | 640 |
| band, shadow order, parked shadows trusted | 0.6 / 0.9 | 39,011.6 | 0.825x | 84.6% | 0.735 | 412 |
| band | 0.9 / 0.95 | 40,490.2 | 0.795x | 78.1% | 0.861 | 921 |
| band | 0.9 / 1.0 | 44,878.8 | 0.717x | 71.2% | 0.882 | 1,353 |
| band | 0.95 / 1.0 | 47,280.3 | 0.681x | 66.8% | 0.901 | 1,622 |
| band | 0.99 / 1.0 | 55,673.1 | 0.578x | 58.2% | 0.923 | 1,674 |

**No calibration reaches the incumbent's operating point.** Opening the band moves mean KV
monotonically from 0.704 to 0.923 — through and past the incumbent's 0.808 — while span degrades
monotonically. There is no setting on that curve at 0.808 KV and 32,185 s.

The tight bands fail by over-throttling (KV far below the incumbent's, cache ageing out because
held sessions cannot return); the open ones by over-committing (preemptions up 30x). The reason the
0.6/0.9 pair cannot work here at all: **the demand-side occupancy of the incumbent's own run sits at
very nearly 100% of the pool** (~240 running sessions at ~15k tokens each), so "admit below 60%" is
never true. The proposed numbers describe a physical occupancy that this quantity is not.

## 5. What this establishes

- Under a realistic information model, a turn-length estimate does **not** beat a tuned constant
  buffer on this deployment, in either the reserve formulation or the two-threshold formulation.
- In the two-threshold structure the estimate is not merely neutral, it is negative: holding by
  shadow is worse than holding by context (0.840x against 0.968x), and trusting the shadow for
  parked sessions is worse than not trusting it (0.825x against 0.840x). Both were measured only in
  the starved regime, so treat them as unresolved rather than settled.
- Stating the level as a watermark instead of a per-session constant is worth about 6.5% span — but
  it is a larger buffer under another name, and it fails the consumed-set gate exactly where the
  sweep's larger buffers already did.
- The incumbent's advantage over a threshold controller is that its admission is a **packing**
  decision inside a residual token budget, not a pass/fail test against a watermark. A single
  scalar threshold cannot reproduce where it operates.

## 6. What is not established

- Whether the 7.0% footprint-ordering gain survives outside the oracle reserve design. It was
  measured with the reserve driving admission, which is the thing this scheduler can no longer do.
- Any band behaviour between 0.9 and 0.99 admission, or with a band whose width is set from the tick
  interval rather than chosen. One point per setting, one seed, no repeated runs.
- Small pools. A band whose width cannot hold one session's working set livelocks; the incumbent
  ports upstream's capacity rule but not upstream's 30-minute forced resume, so neither arm has a
  breaker. `tests/test_agentic_session_scheduler.py` avoids that regime deliberately.
- Real vLLM behaviour, other traces, other batch sizes. The constant's optimum is workload-tail
  driven, so a trace with a different generation distribution could land elsewhere.
- Abandoning doomed trajectories, staleness-preferential admission, and heterogeneous placement with
  a length estimate. None was implemented; see the notes for why each is ranked as it is.
