# How a run goes

One clock and one event queue sit at the center of every run. Cost models fitted on profiler
records feed it from one side, a workload and a policy preset from the other, and what it
writes is read back by analysis.

:::{image} /_static/img/simrl-system-map.png
:alt: The SimRL system map, with the simulator's clock and queue at the center
:width: 100%
:align: center
:::

This page is the tour. {doc}`/pipeline/simulation/index` owns what one run does, and
{doc}`/pipeline/simulation/how-it-works/index` owns the clock and the queue.

## What happens, in order

These five steps repeat for every training step of a run.

1. **Workload arrives.** The simulator's workload hands the router groups of prompt and
   response lengths to run.
2. **The router dispatches.** The staleness policy's `admit_quota` gates a group's first
   placement, and a group that passes is admitted whole, so its siblings queue for an instance
   without being gated again ({doc}`/pipeline/simulation/routing`).
3. **An engine generates.** The chosen engine advances its KV cache and request queue, one
   committed event at a time.
4. **Training consumes and publishes.** A full batch starts a training step, and when the step
   ends it publishes updated weights back to the engines.
5. **Telemetry is written.** Logging is commit-only, so a record lands when state is committed
   and never for an event that may still be undone, and nothing but `run.log` is written if
   `log_telemetry=false`.

Diagnosis and the plots read that telemetry back once the run has written it. Forecast is the
one output that does not: it reads a live simulator's state, which is how a router strategy can
consult it in step 2.

## Four outputs, four questions

- **Telemetry** answers what happened. It is the event stream a run writes as it goes.
- **Plots** answer what it looked like. They render that telemetry into figures.
- **Diagnosis** answers where the time went. It reads a finished run's telemetry and explains
  a wait or a staleness breakdown.
- **Forecast** answers how much longer the work in flight takes. It reads a live simulator's
  scheduling state rather than a finished run's telemetry.

See {doc}`/pipeline/simulation/outputs` for what each telemetry stream records, and
{doc}`/pipeline/analyze/index` for what diagnosis and forecast each compute.
