# Blog post 2: measuring the staleness mechanisms in SimRL

The second post in the async-RL staleness series. Post 1
(`/apdcephfs_zwfy/share_303760348/lhy/ft_local/blog/async-rl-staleness-blog.zh-CN.md`)
reads ten frameworks' source and classifies each one's staleness control into L1
admission / L2 rollout-runtime / L3 pre-training filter, then asks two questions it
does not answer. Post 3
(`/apdcephfs_zwfy/share_303760348/lhy/ft_local/blog/psrl-staleness-blog.zh-CN.md`)
answers the second one by designing the Reserve-Occupy protocol. This post answers
the first: **what do those mechanisms actually do, measured, under one fixed
hardware/workload budget.**

Output: `/apdcephfs_zwfy/share_303760348/lhy/ft_local/blog/simrl-staleness-blog.zh-CN.md`,
titled 异步 RL 框架的 Staleness，究竟怎么控制（二）？

## Why simulation at all

Each framework pins its own training and inference backends, versions, and launch
paths. Aligning ten of them on one cluster so that a throughput difference means
"different staleness policy" rather than "different vLLM build" is not practically
achievable. So the post reproduces each framework's *staleness control mechanism*
inside one simulator and compares those, stating plainly that this is a comparison of
mechanisms under a shared cost model, not of shipped systems.

That shifts the burden onto the simulator's fidelity, which is why Part I leads with
alignment evidence against a real verl run before any mechanism result appears.

## Measured regime

Identical for every point in Parts II and III:

```
model        Qwen3-8B
hardware     1 node, 8x H20
rollout      2 instances x TP1                (2 GPUs)
training     Megatron TP2 / PP3 / DP1         (6 GPUs)
algorithm    GRPO, group_size 8
batch        16 prompt groups = 128 responses per training step
n_versions   10
trace        outputs/workload/qwen3_8b_dapo_38912_tp1/joint.jsonl
             1024 groups x 8, prompt cap 1024, response cap 38912
             prompt median 138 / p95 246; response median 8673 / p95 25251
             truncated_fraction 0.0045
backend      SIMRL_BACKEND=cpp, pinned so every point comes from one engine
rollout cost composed, kernel table outputs/profile/qwen3_8b/kernel_tp1/kernel
train cost   outputs/cost/qwen3_8b_tp2_pp3_thd/training_hydraulis.json
```

This is post 3's regime, item for item, so a reader can carry numbers across the two
posts. It is **not** the regime of
`examples/simulate/staleness_throughput/common.sh` as checked in today
(`BATCH_SIZE=8`), so `common.sh` moves to `BATCH_SIZE=16` as part of this work and
every figure under `examples/simulate/staleness_throughput/*/figures/` is regenerated.

Two deliberate exceptions, both labelled as such in the post:

- **Part I's verl alignment pair** is at batch 32 / response cap 10240, because those
  are the real verl run's own settings and cannot be changed after the fact.
- **E8's robustness check** re-runs Part III-4 at cap 10240.

### The cap-38912 extrapolation, and how it is answered

At cap 38912 an unsplittable 38912-token sequence forms a training microbatch outside
`training_hydraulis.json`'s fitted domain on four features at once, worst case
`sum_squared_tokens` at 8.27x its fitted bound (the quadratic attention term). The
functional form being extrapolated along is physically correct — THD attention cost
really is `sum(s^2)` over `cu_seqlens` segments — so this is extrapolation along a
right-shaped feature rather than a blind fit, but it is still extrapolation.

Post 3 published in this regime, so consistency argues for keeping it. The answer is
not a footnote but E8: re-run the cross-framework comparison at cap 10240, which sits
entirely inside the fitted domain, and show the ordering is unchanged. If the ordering
*does* change, the post reports the cap-10240 ordering as the claim and the
cap-38912 figure as the post-3-comparable one, and says why.

## Part I: method

1. **Why simulation** (above), stated in two paragraphs.
2. **SimRL in one paragraph**: given each trajectory's length as input, it reproduces
   the scheduling of a real async RL run — admission, routing, KV admission and
   preemption, batch assembly, training step cost — against cost models fitted on the
   same hardware. A dedicated post will cover it; here it is a measurement instrument.
3. **Alignment evidence** (E1): the real-vs-simulated instance-load pair, plus
   `srl-compare`'s agreement table. The real run is verl
   `trainer.v1.trainer_mode=separate_async`, `num_warmup_batches=1`,
   `max_off_policy_threshold=1`, `max_off_policy_strategy=drop`, 5 training steps,
   batch 32 groups x 8, cap 10240, same model and mesh.
4. **Workload** (E2): prompt and response length distribution of the regime's trace,
   one figure, with the long response tail called out as the thing that generates
   staleness in the first place.

## Part II: per-framework results

### The metric, and how to read the figure

Effective throughput is **tokens that reached a training batch, divided by the run's
span**, in tokens/s. Discarded tokens are excluded from the numerator but their
generation still consumed the span, so a mechanism that discards pays for it twice.

The figure itself, per `srl/visualizer/staleness_sweep.py` as it actually behaves:

- **Bar height** = full *generation* throughput, consumed plus discarded, over span.
- **Blue segments** = consumed tokens, one shade per `staleness_true` level, on a
  colormap fixed at vmin 0 / vmax 6 so one staleness is one blue in every figure.
  The blue total is the effective throughput.
- **Hatched grey segments** = generated-then-discarded tokens, one hatch per
  `drop_reason`. In this lineup that is `l2_abort` and `l3_stale`; the
  `queue_overflow` reason belongs to the legacy verl policy, which Part II excludes.
- **Orange line, right axis** = the *achieved* maximum staleness of any consumed
  trajectory in that run. Not the knob (already on x), and not a throughput.
- **Red cross** on that line = the achieved maximum exceeded the ceiling the knob is
  designed to impose (`_CAP_RULES`). This is the post's operational test for "does
  this knob actually bound staleness".

`examples/simulate/staleness_throughput/README.md` currently claims the line is the
effective training throughput. That is wrong against the code and is corrected as part
of this work, together with the same sentence in
`docs/superpowers/specs/2026-10-23-staleness-throughput-sweep-design.md`.

A caveat the post must carry: a flat figure is ambiguous. With 2 rollout GPUs against 6
training GPUs on this trace, a preset whose admission never opens runs fully
synchronously — everything at S0, nothing discarded, no threshold binding at any
value. Before reading anything into a flat figure, check whether admission opened.

### Lineup

Ten collapsible sections, one per framework, matching post 1's ten and in post 1's
order, so a reader can click back and forth. Thirteen figures, because three
frameworks have a second configuration post 1 treats as a distinct mechanism:

| § | framework | swept knob | pins | why this knob |
|---|---|---|---|---|
| 1 | verl | `num_warmup_batches` x `max_off_policy_threshold` | `strategy=drop` | the two-knob grid is the richest figure in the set and Part III-2 reuses it |
| 1b | verl | same grid | `strategy=wait` | post 1's claim that `wait` does not bound staleness needs its own evidence |
| 2 | TRL | `max_staleness` | — | its one knob; drives L1 and L3 together |
| 3 | AReaL | `max_head_offpolicyness` | — | its one knob |
| 4 | SkyRL | `max_staleness_steps` | — | its one knob |
| 5 | OpenRLHF | `async_queue_size` | `partial_rollout_enable=true` (policy asserts otherwise) | its one knob |
| 6 | slime | `group_prefetch_factor` | `server_concurrency=B*G/N`, `N_VERSIONS=32` | the admission threshold; the flush axis is not a staleness bound |
| 7 | ROLL | `async_generation_ratio` | — | one knob drives L1, L2 and L3 |
| 8 | prime-rl | `max_off_policy_steps` | defaults, i.e. `target_lag=1` | post 1's stated bound. Expected flat, and the flatness is the finding |
| 8b | prime-rl | `target_lag` x `max_off_policy_steps` | — | shows the bound is real once admission opens; also where the livelock lives |
| 9 | Dressage | `keep_versions` | — | its L3 version window |
| 10 | NeMo-RL | `max_staleness_versions` | `sampler=windowed` | the strict configuration |
| 10b | NeMo-RL | `max_lookahead_versions` | `sampler=in_order` | the no-discard configuration post 3 builds on |

Each section: the figure, what the knob is in that framework's own code, what the
figure shows, and which post-1 claim it confirms or complicates. Post 1's legacy verl
`fully_async` mode is not included — post 1 does not analyse it and it would need its
own explanation of a non-version-count knob.

PSRL is excluded from Part II entirely; it has not been introduced yet.

### prime-rl, specifically

`max_off_policy_steps` is expected to produce six identical points: all tokens at S0,
0% waste, no bound ever binding. The reason is mechanical and worth the paragraph —
`admit_quota` gates on `dispatch_index >= train_version + target_lag` with `target_lag`
defaulting to 1, so dispatch can never build the lead that staleness needs to develop,
at any `max_off_policy_steps`. §8b then opens that gate and shows the bound holding.
At the loose end of `target_lag` the simulation livelocks (the admission gate stops
opening at all); that point is reported, not hidden, with the mechanism named.
`check_same_consumption` only gates equal trajectory counts, not equal version counts,
so a livelocked short point is **not** automatically rejected by the sweep's own gate —
the post must exclude it from any rate comparison by hand and say so.

## Part III: discussion

### III-1. Do L1-only frameworks really bound staleness?

Post 1 argues a single slow trajectory can hold one admission slot across many
versions while short trajectories keep the training side advancing, so a count-based
L1 cannot bound an individual trajectory's staleness. Part II's red crosses are the
aggregate evidence. III-1 adds the per-batch picture (E4): for the tightest knob
setting of an L1-only framework, a stacked bar per training batch coloured by actual
staleness, over a long enough run for the tail to bite, with the over-limit segments
circled.

Lead example: AReaL at `max_head_offpolicyness=1`. Companion panels: SkyRL at its
tightest (same L1 formula plus a warn-only L3, so it demonstrates that counting
violations is not controlling them) and slime at its tightest.

### III-2. How does L1 admission actually act?

Two halves.

**(a) Loosening admission can cost throughput.** Observed in the batch-8 data for
AReaL: throughput peaks at knob=2 and falls at 4 and 5 while staleness keeps growing.
Attribute it from the run streams rather than asserting a cause — `num_preemptions`,
`num_aborts`, `reprefill_tokens` per consumed trajectory, and the span split between
rollout-bound and training-bound. The candidate mechanism is KV-pool oversubscription:
more admitted work means more preemption, and preempted trajectories pay re-prefill,
so generation throughput per resident request falls. The `analysis` subagent runs this
attribution; the post states only what the telemetry supports.

**(b) Strict bounds differ in how their L1 couples to the bound.** verl `drop` exposes
admission separately (`num_warmup_batches`) from the bound
(`max_off_policy_threshold`), so a tight L1 and a loose bound can be set together.
TRL has one knob: `max_inflight_tasks` defaults to `max(max_staleness,1) * batch_size`,
so raising the bound necessarily raises admission. Compare the two at matched
*achieved* staleness, not matched knob. The expected mechanism is that verl can keep
admission tight and avoid L3 drops; whether that converts into higher effective
throughput is the measurement, since tight admission also idles rollout — post 3
already has a counter-example where TRL beats verl `drop` despite discarding more.

### III-3. How do L2 and L3 act?

The outline's original pairings do not survive the code. AReaL's L1 is
`(ofp + V + 1) * B - (accepted + running)` with a never-decrementing `accepted`: a
progress-coupled cumulative bucket. TRL's is `max(k,1) * B - buffered` with `buffered`
decremented at generation completion: a flat concurrency cap. Different mechanism
classes, so AReaL-vs-TRL is not an L3 ablation. ROLL's L1 is algebraically AReaL's, not
TRL's (`srl/policy/roll.py`'s own docstring says so), so ROLL-vs-TRL is not an L2
ablation either.

Two clean ablations are used instead.

**Primary, zero confound — NeMo-RL's own sampler ladder.** One policy class, one knob
(`max_staleness_versions`), and `_gate_window()` returns the same value for all three,
so L1 is byte-identical across the ladder:

| sampler | L1 | L2 | L3 |
|---|---|---|---|
| `ready_first` | ✓ | ✗ | ✗ |
| `weight_fifo` | ✓ | ✗ | ✓ version filter at sampling |
| `windowed` | ✓ | ✓ cancel at publish | ✓ version filter at sampling |

`weight_fifo - ready_first` is L3's marginal effect; `windowed - weight_fifo` is L2's.
Swept over `max_staleness_versions` 1..5. Requires two new `_CAP_RULES` entries, since
a `primary_label` absent from that dict silently disables the red-cross check.

**Secondary, cross-framework — AReaL to ROLL.** Same L1 bucket, ROLL adds an L2 cohort
GC at publish and an L3 consume floor. Confirms the ladder's conclusion survives
outside one codebase. Note that ROLL fuses L2 and L3 at the same event (its `on_publish`
GC purges finished and running cohorts together), which is exactly why the NeMo-RL
ladder is needed to separate them.

### III-4. Overall comparison

All ten frameworks' effective throughput against *achieved* maximum staleness 1, 2, 3 —
achieved, not knob, because several frameworks' knobs are off by one or are not version
counts at all. Discarded throughput shown as a hatched overlay so the cost of each
bound is visible. PSRL is **not** in this figure.

Then E8's cap-10240 version of the same figure, as the robustness check.

## Figures

Visual language follows post 3: hand-drawn style (Kalam + LXGW WenKai), Chinese titles,
numbered section labels, footnote lines, exported through the blog repo's existing
Canvas / MathJax / font pipeline to `-blog.png`, `-blog.svg` (text as paths) and
`-blog.editable.svg`.

New script `scripts/draw_simrl_experiments.py` in the blog repo, sharing post 3's style
layer. One difference from post 3's `draw_psrl_experiments.py`: data comes from
`srl.diagnosis.staleness.staleness_breakdown` over the run directories directly, not
recovered from SVG path coordinates. Post 3 recovered from SVG because its source runs
were gone; these runs are on disk, so pixel recovery would add error for nothing.

Part II's thirteen figures keep the stacked-bar / staleness-line / cap-cross encoding
that `srl/visualizer/staleness_sweep.py` already produces, restyled. They are not
redesigned — the encoding is what Part II's "how to read this" paragraph explains, and
changing it would desynchronise the post from the repo's own figures.

## Experiments

| id | what | new points |
|---|---|---|
| E1 | Part I alignment: re-render both instance-load figures as SVG, re-run `srl-compare` for current agreement numbers | 0, runs exist |
| E2 | Part I workload length histogram | 0 |
| E3 | Part II: thirteen sweeps at the regime | ~114 |
| E4 | III-1 per-batch staleness composition, long runs (~50 versions) for AReaL / SkyRL / slime at tightest | 3 long runs |
| E5 | III-2: verl grid reused from E3; AReaL non-monotonicity attribution; TRL vs verl at matched achieved staleness | ~15 |
| E6 | III-3: NeMo-RL three-sampler ladder x 1..5 (windowed's five reused from E3); AReaL/ROLL reused | ~10 |
| E7 | III-4: ten frameworks at matched achieved staleness 1/2/3 | ~30 |
| E8 | III-4 repeated at cap 10240 | ~30 |

### Gates

Carried over from `sweep.sh`, and they refuse rather than warn:

- Every point in a comparison consumes the same trajectory count. Throughput is a rate,
  so a point that ended early scores arbitrarily well.
- **Additionally**, and not covered by the existing gate: every point in a comparison
  completed the same number of training versions. This is the hole the prime-rl
  livelock falls through, and III-4 compares across frameworks where it matters most.
- The engine `.so` md5 is unchanged across a sweep.
- `log_exclude=instance,rollout_step` on every run, instance stream deleted after. The
  shared filesystem quota is chronically full and a sweep that fills it produces
  truncated traces that look like failures.
- No cross-framework throughput claim is made at a point where either side livelocked
  or hit its own axis floor's degenerate case.

## Code changes

In SimRL:

- `examples/simulate/staleness_throughput/common.sh`: `BATCH_SIZE` 8 -> 16.
- `examples/simulate/staleness_throughput/`: new grids for the NeMo-RL sampler ladder.
- `srl/visualizer/staleness_sweep.py`: two new `_CAP_RULES` entries for the ladder's
  labels.
- `examples/simulate/staleness_throughput/README.md` and the 2026-10-23 spec: correct
  the stale claim about what the orange line encodes.
- `examples/simulate/staleness_throughput/RESULTS.md`: regenerated for the new regime.
- A reusable reducer for per-training-batch staleness composition, promoted out of
  `examples/simulate/staleness_post3/plot_correctness_grid.py` into `srl/diagnosis/` so both
  posts' figures read one implementation.

In the blog repo:

- `simrl-staleness-blog.zh-CN.md`, the post.
- `scripts/draw_simrl_experiments.py`, the figure script.
- `assets/simrl-staleness/`, the figures.

## Out of scope

- Real-GPU end-to-end validation of any Part II or Part III result. The post claims
  mechanism comparison under a shared cost model and says so.
- Training convergence or reward quality under any staleness setting. This is a systems
  post; staleness's effect on learning is stated as motivation only.
- Redesigning the Part II figure encoding.
- Any PSRL result. Post 3 owns those.
