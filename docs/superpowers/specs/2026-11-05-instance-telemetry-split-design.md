# Split per-request instance detail out of the default telemetry

Date: 2026-11-05

## Problem

A default `examples/simulate/verl_aligned.sh` run (verl_v1/drop, batch 32 x group 8,
2 instances, 5 versions, 1280 consumed + 1024 dropped, 6414.7 s simulated) spends almost
all of its wall clock writing one telemetry stream, and none of that time is simulation.

Measured on an idle node with the same configuration:

| Telemetry | Wall | CPU (user+sys) | Peak RSS | Logs |
|---|---:|---:|---:|---:|
| `log_telemetry=false` | 13.9 s | 14.2 s | 242 MB | 0 |
| only `instance` excluded (`+log_exclude=instance`) | 14.3 s | 19.0 s | 425 MB | 38 MB |
| all streams, `output_dir` on tmpfs | 159 s | 165 s | — | 2.2 GB |
| all streams, `output_dir` on the shared FS | 212 s | 153 s (CPU 72%) | — | 2.2 GB |

All four arms produce the same result (Consumed 1280, Throughput 1610.2 tok/s,
sim_time 6414.74 s), so the difference is telemetry cost, not simulation behaviour.
Excluding only `instance/*` recovers the entire gap; the shared filesystem accounts for
roughly 50 s of it, and Python-side record construction for the rest.

A `py-spy` sample of the full run (6707 samples) attributes the time as follows:

| Share | Frame |
|---:|---|
| 47.2% | `_to_jsonable` (`srl/telemetry/store.py`) |
| 15.0% | `_req_len_snapshot` (`srl/telemetry/writer.py`) |
| 11.9% | `json` `iterencode` |
| 6.3% | the dedup-fingerprint generator in `emit_instance` |
| 4.1% | `is_dataclass` inside `_to_jsonable` |
| 2.2% | `isinstance` in `_to_jsonable` |
| ~5% | `speculate` / `commit` / `peek` (the actual simulation) |

The root cause is that one `instance/{id}` record serves two consumers with unrelated
needs:

| Fields | Consumer | Written by a real run? |
|---|---|---|
| `num_running_reqs`, `num_waiting_reqs`, `kv_cache_usage` | `srl/visualizer/plots.py`, `srl/cli/compare.py` | yes |
| `running_len`, `waiting_len` (5 fields x every resident) | only `srl/diagnosis/timeline.py` | no |

The per-request maps are about 99% of the bytes and of the Python work, are simulator-only,
and are needed only when reconstructing per-request phase timelines. Writing them on every
committed event makes the default run 11-15x slower than the simulation it describes.

A second, independent cost sits on the read side: `srl/diagnosis/timeline.py` and
`srl/visualizer/plots.py` both materialize a whole instance stream with
`list(store.iter(...))`, and `srl/cli/compare.py` does the same. At 16.3 KB per record for
139k records, that is a 9.0 GB peak. A standalone
`python -m srl.cli.plot <run_dir> --only instance_load` reproduces 24.6 s / 8.9 GB on the
existing logs.

## Design

### Streams

`instance/{id}` carries aggregate occupancy only:

```
t, instance_id, tp, num_running_reqs, num_waiting_reqs, kv_cache_usage
```

`total_ctx` and `kv_blocks_used` are removed. Neither has a consumer: `total_ctx` on the
telemetry record is read by nothing (`InstanceLoad.total_ctx` in the router is a separate
field), and `kv_blocks_used` appears only in the writer. Keeping fields nobody reads is
the same class of mistake as keeping a compatibility path.

The shared part of this schema is exactly what `srl/telemetry/psrl_log.py:_write_instances`
already writes for a real PSRL run, so the simulator-only per-request detail is the only
asymmetry left, and it moves out.

`instance_detail/{id}` carries the per-resident state, and is written only when detail
logging is on:

```
t, instance_id, running_len, waiting_len
```

### Writer

`srl/telemetry/writer.py::SimTelemetry.emit_instance`:

1. If both streams are suppressed or disabled, return without reading anything.
2. Default path: read scalars only — `t_local`, `n_running`, `n_waiting`, `blocks_used()`,
   `tp` — and write one aggregate record. This path never touches `inst.running` or
   `inst.waiting`, which is where pybind rebuilds a whole Python list per read.
3. Detail path (`log_instance_detail=true` and the stream not excluded): read each queue
   once, build `running_len` and `waiting_len`, and write `instance_detail/{id}`.
4. The aggregate dedup key becomes `(t, n_running, n_waiting, kv_used)`. It covers every
   field the record carries except `instance_id` and `tp`, which are constant per instance,
   so the per-request fingerprint adds nothing; two samples at the same `t` with different
   occupancy (the abort discontinuity the plot relies on) still both survive. The detail
   stream keeps the richer `(t, n_running, n_waiting, kv_used, gen_fp)` key because it reads
   the vectors anyway.

When detail is enabled, the single vector read serves both records. The two streams are
suppressed independently: `log_exclude=instance` with `log_instance_detail=true` writes
detail only, and the reverse writes aggregate only.

### Configuration

`srl/config/schema.py` adds `log_instance_detail: bool = False`, and
`srl/config/defaults/simulate.yaml` declares it too, because Hydra struct mode rejects a
`+log_instance_detail=true` override for a key the composed config does not contain.
`srl/cli/main.py` passes it into `SimTelemetry`. There is no dual-write and no reader fallback:
`log_exclude` keeps its current meaning, and the detail stream simply does not exist unless
the flag is set.

### Consumers

- `srl/visualizer/plots.py::plot_instance_load` and `srl/cli/compare.py` read the same
  aggregate fields they read today; no code change is required beyond the schema above.
  `_tp_by_instance` still reads `tp` from the first row.
- `srl/diagnosis/timeline.py::_engine_phases` reads `instance_detail/*` and iterates with
  `itertools.pairwise(store.iter(...))` instead of `list(...)`, so peak memory is O(1) in
  the number of records rather than O(file size).
- Every other reader of the per-resident maps moves to `instance_detail/*` as well:
  the replay drivers under `workflow/` (which enable the flag whenever they write telemetry,
  and `workflow/analysis/scripts/replay.py` refuses a driver that does not),
  `scripts/analysis/stall_attribution.py` (errors naming `log_instance_detail=true` when the
  stream is absent), and `examples/analysis/diff_backends.py` (default mode turns the flag on
  so the per-resident cross-backend comparison survives; `--mode batching` excludes both
  streams).
- With no detail stream present, `request_phases` raises an error naming
  `log_instance_detail=true` rather than silently returning timelines that only contain
  router-queue and weight-load gaps.

### Migration

Old output directories contain `running_len`/`waiting_len` inside `instance/*`. After this
change `request_phases` does not read them and errors as above. Per the project contract
there is no compatibility path: re-run with `log_instance_detail=true` to diagnose phases.

## Expected result

Measured by the end-to-end gate on `examples/simulate/verl_aligned.sh` (5 versions):

| | Before | `log_telemetry=false` | Default after | Detail on |
|---|---:|---:|---:|---:|
| Wall | 159-212 s | 10.80 s | 17.71 s | 118.84 s |
| Logs | 2.2 GB | 0 | 55 MB | not recorded |
| Peak RSS of the run | not recorded | 242 MB | 508 MB | not recorded |

Wall and log figures for the default arm are dominated by the aggregate stream (~21 MB of
`instance/*`) plus `rollout_step` (~32 MB) and `request` (~5 MB), which this design does
not change. The plotting-side peak memory is not measured here; the streaming reader makes
it independent of the number of records, but no figure is claimed.

## Verification

- `tests/test_sim_telemetry.py`: default emits aggregate records only, and a fake backend
  that counts `running`/`waiting` property reads records zero of them; with
  `log_instance_detail=true` both streams are produced with correct contents; suppressed
  streams do not read the vectors either.
- `tests/test_diagnosis_timeline.py`: reconstruction without `instance_detail` raises the
  named error; with detail enabled, phases are field-for-field identical to the current
  implementation on the same fixture.
- `tests/test_plots.py`: `instance_load` renders from aggregate-only logs.
- End-to-end gate: `examples/simulate/verl_aligned.sh` produces the same Consumed,
  Throughput, and sim_time as `log_telemetry=false`, and default wall time is at most 2x
  the no-telemetry baseline.
- `tests/test_config.py`: composing the simulate config with `log_instance_detail=true`
  resolves.

## Non-goals

- No event-delta or columnar/binary encoding. The split already removes ~99% of the
  default cost; those formats would only help a consumer that needs the per-request detail
  fast, and none does today.
- No change to `rollout_step`, `request`, `train`, `gateway`, or `reshape`.
- No change to the real-run converter; its instance schema is already the aggregate one.
