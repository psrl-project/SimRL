# Telemetry `exclude`: when a sweep may drop a stream, and how to pass it

A validate sweep normally runs at `telemetry_level="off"` and pays nothing for logging. A point
whose deliverable is a figure or a reader-backed diagnosis needs telemetry, and at that point the
question is which streams that deliverable actually reads. `exclude` is the knob: the level still
says "write this stream", and the store drops the named streams at the source.

## 1. Which streams the engine's own behaviour depends on

The simulator chooses between two engine paths from one predicate,
`SimTelemetry.instance_stream_suppressed(instance_id)`: it is true only when **both**
`instance/<id>` and `instance_detail/<id>` are suppressed. When it is true, that instance commits
runs of iterations in one batch instead of one event at a time (`_batch_bound`).

- Dropping `instance` (through the level or through `exclude`) flips that instance onto the batched
  path. That is a change in how the run executes, and this project's rule is anyway that a run at
  one logging level is never compared against a run at another.
- Dropping anything else, `rollout_step` included, leaves the path and the simulated trajectory
  alone. The store still writes `instance/`, so `instance_stream_suppressed` stays false.

## 2. How to pass it

- **CLI / Hydra runs:** `telemetry.exclude=[rollout_step]`. `srl/cli/main.py` reads
  `cfg.telemetry.exclude` and passes it to `JsonlStore(..., exclude=...)`. The value is a list, so
  several streams are `telemetry.exclude=[rollout_step,request]`.
- **In-process validate drivers:** the driver owns the store, so it passes the tuple itself:
  `JsonlStore(point_dir / "logs", overwrite=True, exclude=("rollout_step",))`. `SimConfig` has no
  `exclude` field; `telemetry_level` and the store are separate inputs to `Simulator`.
- **Record it on the row.** `collect.logging_state` records `enabled`, `instance_detail`,
  `suppressed` and `engine`. It does **not** record `exclude`, and excluding `rollout_step` leaves
  `suppressed` false, so a row with the exclusion and a row without it look identical. Either use
  one exclusion policy for every arm of a comparison, or stamp the policy on each row yourself
  (`row["telemetry_exclude"] = [...]`).

## 3. What each deliverable reads

| deliverable or reader | streams it reads | may `rollout_step` be excluded? |
|---|---|---|
| `instance_load.png` (`srl-plot --only instance_load`) | `instance`, `train`, `gateway`, `agent`, `reshape`, `request` (consume events), `offline` | yes |
| `srl-compare` (`srl/cli/compare.py`) | `instance`, `offline` | yes |
| diagnosis timeline / critical path / bounds | `request`, `train`, `instance`, `offline` | yes, unless a reader below is also run |
| diagnosis readers `agentic_cache`, `session_scheduler`, `agentic_trace` | `request`, `rollout_step`, `instance`, `probe/*` | no |
| the brief (`srl/telemetry/brief/`) | `rollout_step`, `request`, `instance`, `train`, `gateway`, `buffer`, `reshape`, `offline`, `agent` | no, its rollout section merges step intervals with instance occupancy |
| `srl-plot --only rollout_step` and `--only throughput` | `rollout_step` (+ `instance`) | no |
| `plot_instance_load`'s colocated cover | `offline` (written at `standard`) | yes |

## 4. What it is worth

Measured on the 9B SWE colocate-vs-disaggregate sweep (`2026-11-24-colocate-vs-disaggregate-9b`):

- `rollout_step` was the largest single stream. On a batch-16 point the first three minutes wrote
  about 30 MB of `rollout_step` against about 50 MB of everything else.
- Logging at `standard` was 36% to 46% of the wall time of the isolated batch-64 profile, so the
  streams are a first-order cost, not a rounding error.
- Excluding `rollout_step` keeps the load figure complete and does not change which engine path the
  run takes, so it is the default exclusion for a figure-producing sweep that does not also run the
  brief or the step-level diagnosis readers.

## 5. Rules of thumb

1. Spans only, no figures: `telemetry_level="off"`, no store, no exclusion debate.
2. Figures (load, timeline) but no brief or step-level diagnosis: `standard` plus
   `exclude=("rollout_step",)`.
3. Brief or `agentic_cache` / `session_scheduler` / `agentic_trace` diagnosis: keep
   `rollout_step`; the figure payoff is not worth rerunning the point.
4. Never mix different levels or different exclusion policies in one comparison table. If a point's
   logging policy changes, its span is a different run's span.
5. A later reader that re-runs the point must be given the same policy through `rerun.spec`; put
   it in the spec the driver stores on the row, otherwise the re-run silently writes a different
   set of streams.
