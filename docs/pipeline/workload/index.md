# Workload

A workload supplies the simulator with request shapes: how long each prompt is, how long each
response turns out to be, and which responses belong to the same prompt. The code is
`srl/workload/`, and the simulator consumes it through one class, `GroupedWorkload`: an
ordered, cycling sequence of **groups**, each a prompt length plus the lengths of its
responses.

:::{figure} /_static/img/deck/workload.png
:alt: Two sources of response lengths, an assumed distribution and a real rollout trace, feed one prompt. That prompt is sampled n times, and each response runs until it finishes or reaches the length cap.
:width: 100%
:align: center

Response lengths come from an assumed distribution or from a recorded rollout. Every prompt is
sampled `n` times as one group, and a response ends at its own length or at the cap.
:::

## Three ways to build a GroupedWorkload, and the choice between them

**Parametric distributions** (`source: distributions`) sample prompt and response lengths from
analytic families. No GPU, no data, instant. Prompt and response lengths are drawn
**independently**, and every group holds exactly one response, so `group_size` is 1. Use them
for sensitivity studies, for sweeping a shape you have no data for, and for any run where you
care about the simulator's behaviour rather than a specific model's workload.

**A joint group trace** (`source: trace`, config group `workload=dapo_trace`) replays measured
prompt and response lengths from a real model on a real dataset. It preserves each prompt's
length, all *n* of its response lengths, and the group boundary. Use it to reproduce a
specific training job, and for anything involving group-relative advantage (GRPO, DAPO), which
is meaningless without group boundaries. {doc}`/pipeline/workload/trace-collection` covers how one is collected.

**A statistical fit of a joint group trace** (`source: fit`, config group `workload=fitted_trace`)
samples a LARGER synthetic trace from a model fit on a SMALL real one. Collecting a real trace at
simulation scale defeats the point of simulating: if you can run the full scale for real, you
don't need a simulator. Fitting from a small trace and sampling more from it lets you stress-test
scales and ranges the small collection never reached. See "Fitting a larger synthetic trace from
a small one" below for how it differs from the two sources above.

The distinction that matters is **correlation and grouping**. Parametric distributions give
you two independent marginals, so a long prompt is no more likely to produce a long response
than a short one, and eight responses never share a prompt. A joint trace preserves both. Group
boundaries also decide what the rest of the simulator can model: a group's responses are
admitted and consumed together, and responses from one group share prompt blocks in the KV
cache ({doc}`/pipeline/simulation/prefix-cache`).

A parametric workload's `group_size` is 1, so `job.batch_size` is both groups and responses.
With a trace, `job.group_size` defaults to the trace's arity and an explicit value must match
it, otherwise the run stops with `group_size 4 does not match the workload's 8`. A step then
consumes `job.batch_size * group_size` responses.

A past mechanism, `fit-prompt`/`fit-output`, estimated prompt and response length distributions
as two independent marginals and sampled fresh values from each independently. That discarded
the pairing between a prompt and its own responses, and with it the group boundary that DAPO's
group-relative advantage requires, so it was removed. `source: distributions` still samples
prompt and response lengths as two independent marginals **on purpose**: it is a sensitivity
tool for shapes you have no data for, not a replacement for a trace, and makes no claim to
preserve anything a trace would. If you want a parametric shape for it, the next sections show
how to choose parameters by hand from the statistics a trace header already records.

`source: fit` is different: it never samples `prompt_len` independently of the group it came
from. Its "exact" prompt mode bootstraps whole real `(prompt_len, group)` rows together, and
even its "fit" prompt mode, which samples fresh prompt lengths to extrapolate beyond what the
small seed trace covered, explicitly fits and replays the prompt-to-response-length correlation
(a regression from log prompt length to the group's own log-length center) rather than
discarding it, the way the old mechanism did.

A fourth source, `source: agentic`, builds a different workload type entirely (`AgenticWorkload`,
not `GroupedWorkload`) for multi-turn trajectories that pause for a simulated tool call. It has
no parametric path of its own: a measured trace, read from a batch-rollout log by
`parse_batch_rollout` in `srl/workload/agentic/collect.py`, or, from a small one, a statistical
fit (`source: agentic_fit`, config group `workload=agentic_fitted_trace`, see "Fitting a larger
synthetic agentic trace from a small one" below). See
{doc}`/pipeline/simulation/how-it-works/agent` for how the simulator runs one.

## The parametric families

The samplers live in `srl/workload/distributions.py`. Each takes a count and a seed and returns
`list[int]`. A workload config has two blocks, `workload.output.*` and `workload.prompt.*`,
and each block names its family with `name`.

| `name` | Parameters | Shape |
|---|---|---|
| `fixed` | `lo` | every length equal to `lo`, the default prompt block |
| `uniform` | `lo`, `hi` | flat between the bounds, inclusive |
| `normal` | `mu`, `sigma`, `lo`, `hi` | Gaussian, rounded. Draws below `lo` raised to `lo`, above `hi` clipped to `hi` |
| `lognormal` | `mu`, `sigma`, `lo`, `hi` | right-skewed. `mu` and `sigma` are in log space. `lo` defaults to 1 |
| `bimodal` | `short_len`, `long_len`, `long_frac` | two point masses, the shape for a truncated distribution |
| `powerlaw` | `alpha`, `lo`, `hi` | heavy tail, inverse-CDF sampled and clipped to `[lo, hi]` |

Every block also takes `n` (how many lengths to draw, default 200) and `seed` (default 42).
The parametric config groups are `uniform` (the default), `normal`, `lognormal`, `bimodal`,
and `powerlaw`, plus `dapo_trace` for a trace. Each parametric group sets the **output**
family and a prompt block, which is `fixed` at 512 tokens except in `normal`, where the prompt
is a second normal (seed 43, so the two dimensions are not paired). The defaults are in
`srl/config/defaults/workload/*.yaml`.

Select a group and override its keys:

```bash
srl workload=normal \
    workload.output.mu=8192 workload.output.sigma=512 \
    workload.prompt.mu=1024 workload.prompt.sigma=256
```

A key that is not already in the chosen group's YAML needs Hydra's `+` prefix, for example an
upper bound on a lognormal, which `lognormal.yaml` does not declare:

```bash
srl workload=lognormal +workload.output.hi=10240
```

Without the `+`, composition stops with `Could not override 'workload.output.hi'`. Print the
resolved block first with `srl --cfg job workload=lognormal`.

The two blocks may hold different counts. The workload then has `max(len(prompts),
len(outputs))` single-response groups, and each list cycles modulo its own length, so the
sequence repeats with that period. Per-request caps are not part of the family: set
`job.max_prompt_length` and `job.max_output_length` (default `null`, no cap), which truncate
the prompt and stop generation at that length.

## Choosing parameters by hand

Every collected trace stores summary statistics in its header, so you can derive a
parametric approximation without any fitting machinery. For Qwen3-8B on `dapo-math-17k` with
a 10240-token cap, the reference trace in {doc}`/pipeline/workload/trace-collection` recorded this response
distribution:

| Statistic | Value |
|---|---|
| mean | 7804 |
| median | 8690 |
| p95 | 10240 |
| min | 989 |
| truncated at cap | 40.8% |

Two things stand out before you reach for a family:

**The mean is below the median.** That is left skew, which a lognormal cannot produce, because
lognormals are right-skewed by construction. Fitting one here would misrepresent the shape
whatever the parameters.

**41% of responses hit the cap.** The distribution is truncated, not merely skewed: a large
point mass sits at exactly 10240. No smooth two-parameter family reproduces that, and the
honest parametric approximation is `bimodal`:

```bash
srl workload=bimodal \
    workload.output.short_len=6000 \
    workload.output.long_len=10240 \
    workload.output.long_frac=0.41 \
    workload.prompt.name=normal +workload.prompt.mu=150 +workload.prompt.sigma=60 \
    workload.prompt.lo=75 workload.prompt.hi=1024
```

`short_len` is the body, near the median of the untruncated responses. `long_len` is the cap
where the point mass sits. `long_frac` is the truncated fraction. The prompt block is switched
from `fixed` to `normal` with the measured mean and a loose spread. `bimodal.yaml` ships the
prompt as `fixed` with `lo: 512, hi: 512`, so `mu` and `sigma` need the `+`, and `hi` must be
raised or the inherited 512 clips every prompt.

For a genuinely right-skewed length distribution with no cap effect, `lognormal` parameters
follow from the median and the mean:

$$\mu = \ln(\text{median}), \qquad \sigma = \sqrt{2\ln(\text{mean}/\text{median})}$$

which requires mean > median. When it does not hold, the data is telling you the family is
wrong.

## Replaying a trace

```bash
srl workload=dapo_trace \
    workload.trace.path=outputs/workload/qwen3_8b_dapo_tp1/joint.jsonl \
    job.n_versions=16 job.batch_size=64 rollout.n_instances=16 \
    job.max_prompt_length=1024 job.max_output_length=10240
```

`workload.trace.path` is required (`workload.trace.path is required when workload.source is
trace` otherwise). `workload.trace.n_groups` is `0` to read every group, or a positive cap for
a quick smoke run. The trace is read in file order. Once the run has issued every request it
wraps around to the first group, and because the sequence is group-ordered, wraparound
restarts on a group boundary. `batch_size=64` with 8 responses per group consumes 64 prompts
(512 responses) per training step.

## Fitting a larger synthetic trace from a small one

`source: fit` (config group `workload=fitted_trace`) fits a statistical model from a small
real `workload=dapo_trace`-style seed trace (`workload.trace.path`/`workload.trace.n_groups`,
read exactly as for `source: trace`) and samples a larger synthetic one from it
(`workload.fit.n_groups`, `workload.fit.seed`).

Two independent axes, each `workload.fit.prompt_mode`/`workload.fit.group_mode`, either `exact`
or `fit`:

- the **prompt** axis: the marginal distribution of `prompt_len` across groups.
- the **group-internal** axis: given a group, the distribution of its responses around that
  group's own length.

`exact` always bootstraps real data (whole prompt+group rows for the prompt axis, and a real
group's own residual shape for the group-internal axis). `fit` fits a continuous family from
the real data and samples fresh values, extrapolating beyond what the small seed trace covered.
The prompt axis's `fit` mode still fits and replays the correlation between a prompt's
length and its group's response-length center, so synthetic groups are never generated
independently of their synthetic prompt.

`group_size` always comes from the seed trace, and this source does not change it.

```bash
srl workload=fitted_trace \
    workload.trace.path=outputs/workload/qwen3_8b_dapo_tp1/joint.jsonl \
    workload.fit.prompt_mode=exact workload.fit.group_mode=fit \
    workload.fit.n_groups=4000 job.n_versions=16 job.batch_size=64
```

## Fitting a larger synthetic agentic trace from a small one

`source: agentic_fit` (config group `workload=agentic_fitted_trace`) is the same idea as
`source: fit` above, extended to `AgenticWorkload`'s richer shape: fit a statistical model from
a small real `workload=agentic_trace`-style seed trace
(`workload.trace.path`/`workload.trace.n_groups`, read exactly as for `source: agentic`) and
sample a larger synthetic one from it (`workload.agentic_fit.n_groups`,
`workload.agentic_fit.seed`). See the section above for why sampling more from a small real
trace, rather than collecting a real one at simulation scale, is the point.

Five independent axes instead of two, each `exact` or `fit`, any combination:

- **prompt**: the marginal distribution of `prompt_len` across groups, same as `source: fit`.
- **turn_count**: how many tool turns a trajectory has.
- **next_gen_len**: how long each generation turn is, with `first_gen_len` (turn 0) and every
  turn's `next_gen_len` pooled into one axis, since both measure the same thing at different
  positions in a trajectory.
- **tool_tokens**: tokens a tool call injects, per turn.
- **tool_latency**: simulated tool-call wall-clock seconds, per turn.

`exact` bootstraps or resamples real recorded values (a whole real group for the prompt axis, and
one donor trajectory's own real values, resampled with replacement, for the other four, chosen
once per synthetic trajectory and shared across every axis set to `exact` for it). `fit` fits a
continuous family to a pooled, per-trajectory-centered residual, correlated to `log(prompt_len)`
via a regression, the same mechanism as `source: fit`'s group-internal axis, generalized from
a fixed `group_size` draws to each axis's own per-trajectory count (always 1 for turn_count,
`turn_count + 1` for next_gen_len, and `turn_count` for tool_tokens/tool_latency, so a trajectory
with zero turns contributes nothing to the latter two).

When every one of the five axes is `exact`, sampling is a bit-exact bootstrap of whole real
groups, exactly like `source: fit`'s all-exact combination.

Two disclosed limitations, not worked around:

- Every cap (the truncation point mass `fit` mode samples against) is **inferred** from the
  small real seed sample itself (the sample's own maximum), not read from trace metadata: an
  agentic trace carries no recorded generation cap the way a joint trace's header does. A small
  seed sample that never happened to record its true cap will under- or over-estimate it
  accordingly.
- An `exact` content axis does NOT recenter its donor's real values onto a freshly-sampled
  (extrapolated) prompt length when `prompt_mode=fit`, because recentering would need a
  regression for that axis, which only exists when the axis is itself `fit`. Set an axis to
  `fit` if its correlation with an extrapolated prompt length matters for a given use case.

```bash
srl workload=agentic_fitted_trace \
    workload.trace.path=outputs/workload/swe_gym_agentic/agentic.jsonl \
    workload.agentic_fit.prompt_mode=exact workload.agentic_fit.turn_count_mode=fit \
    workload.agentic_fit.tool_tokens_mode=fit workload.agentic_fit.tool_latency_mode=fit \
    workload.agentic_fit.n_groups=4000 job.n_versions=16 job.batch_size=64
```

## A synthetic joint trace

When you need a trace whose dispersion is a controlled variable and have no GPU,
`examples/workload/make_dispersed_trace.py` writes one in the same format:

```bash
python examples/workload/make_dispersed_trace.py \
    --out outputs/workload/dispersed/cv1.0.jsonl \
    --n-groups 400 --mean 8000 --cv 1.0 --rho 0.6 --cap 32768
```

It draws log-lengths from a normal and solves the location so the mean survives truncation at
`--cap`. `--cv` is the coefficient of variation before truncation (a heavier right tail when
larger), and `--rho` is the share of log-length variance that belongs to the prompt rather than
the sample, so that a hard prompt makes all of its responses long. It also takes `--group-size`
(default 8), `--prompt-median`, `--prompt-sigma`, and `--seed`. The result loads with
`workload=dapo_trace`. Its header marks `"provenance": "synthetic-dispersed"`.

```{toctree}
:maxdepth: 2

trace-collection
```
