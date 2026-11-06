---
sd_hide_title: true
---

# SimRL Documentation

```{raw} html
<div class="srl-hero">
  <p class="srl-hero-eyebrow">Discrete-event simulator for asynchronous RL post-training</p>
  <h1 class="srl-hero-title">Predict what your RL job does before you run it</h1>
  <p class="srl-hero-lede">
    Profile once, fit cost models to the records, then replay any
    configuration on CPU. Throughput, waiting time, KV occupancy, and training
    memory, with no GPU in the run itself, apart from an optional KV capacity
    probe.
  </p>
</div>
```

```{raw} html
<div class="srl-hero-figure">
  <img src="_static/img/simrl-capabilities-plain.png" alt="What you can do with SimRL">
</div>
```

```{toctree}
:maxdepth: 2
:hidden:

getting-started/index
pipeline/index
reference/index
development/index
```

## What you can do

Take Qwen3-8B on eight H20s, rollout and training splitting the cluster, staleness bounded at 2:
what throughput does that system reach, how much time is spent waiting, does training memory fit?
SimRL answers without running the job.

- **Simulate a framework.** More than ten typed presets each reimplement one real system's
  admission, runtime and filtering logic, so verl, PSRL, AReaL and the rest replay the same
  workload under their own rules.
- **Design a deployment.** Split GPUs between rollout and training, pick TP for rollout and TP,
  PP, DP, EP and CP for training, and compare throughput and peak memory before touching
  hardware.
- **Predict at runtime.** Forecast ETA, KV occupancy and step timing from a live system's own
  snapshot, then act on it: scale instances or re-parallelize before the batch stalls.
- **Automate research.** Propose a scheduling change, validate it against real simulator runs
  under the same baseline and consumption-set gates a person would check by hand, then diagnose
  where span went and loop back. See `workflow/`.

## Architecture

SimRL is four layers, each with one job. Only Profile needs real hardware as a matter of course,
and it runs once, beforehand. Everything else runs on a CPU, apart from two optional
measurements: collecting a workload trace, and probing KV capacity on a cache miss.

:::{image} /_static/img/simrl-layers.png
:alt: How SimRL is built
:width: 100%
:align: center
:::

Profile
: A **profiler adapter** drives a real system, vLLM, Megatron-Bridge, an FSDP2 launcher, or
  individual CUDA kernels, and normalises what it observes into versioned JSONL. Adapters never
  model anything. They record.

Model
: A **cost model** turns those records into a prediction, either as a `CostArtifact` with a small
  set of coefficients and the input range they are valid over, or as a direct sum over measured
  kernel tables. Models never measure the latency or the memory they predict.

Simulate
: A **discrete-event simulator** replays the rollout and training loop on one clock under a
  staleness policy, asking the cost models for latencies and peak memory as it goes.

Analyze
: The **visualizer** and **diagnosis** turn a run's telemetry into a figure, or into an account
  of where the time went. **Forecast** reads a live simulator's state instead, and answers how
  much longer the work in flight takes, which is what lets two router strategies call it mid-run.
  Analysis never rewrites what a run recorded.

The boundary between the first two is a documented file format. That is what lets a new backend
be added without touching the simulator, and a new cost model be fitted without re-profiling. See
{doc}`/development/architecture` for the full package tree, or {doc}`/getting-started/overview`
for what each layer promises and refuses to do.
