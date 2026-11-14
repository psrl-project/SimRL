# Diagnosis extensions

Diagnosis of a finished run has three extension points. Adding one is adding a file and needs no edit
to an existing one.

| To add | Register with | Scratch home | Promoted home |
|---|---|---|---|
| A new section of `diagnosis.json` | `@register_reader("name")` | `workflow/analysis/experiments/readers/` | `srl/diagnosis/readers/` |
| A new observation recorded during a run | `@register_probe("name")` | `workflow/analysis/experiments/probes/` | `srl/diagnosis/probes/` |
| A new figure | `@register_figure("name")` | `workflow/analysis/experiments/figures/` | `srl/visualizer/figures/` |

A new plugin starts in its scratch home, which is gitignored and is where the analysis agent writes
it. The analysis scripts load every file there when they run. A plugin that proves worth keeping is
moved to its promoted home, which is part of the repository and is imported with the package. The
criteria for that move are in `workflow/_shared/PERMISSIONS.md`.

A reader and a probe are the two halves of one split. A reader only reads a run's telemetry and never
changes what it measures. A probe is the way to record something the built-in streams do not, and it
runs inside a replay. Which of the two a new observation needs is decided by whether the data is
already in a stream.

For who may write each location and what they may not touch, see `workflow/_shared/PERMISSIONS.md`.

---

## Readers

A reader turns one run's reconstruction into named sections of the diagnosis.

```python
from srl.diagnosis.readers.base import Reader, ReaderContext, register_reader


@register_reader("buffer_wait")
class BufferWait(Reader):
    keys = ("buffer_wait",)
    requires = ("buffer", "request")

    def read(self, ctx: ReaderContext) -> dict:
        return {"buffer_wait": ...}
```

| Member | Purpose |
|---|---|
| `keys` | Every top-level key `read` returns. A key `read` returns that is not listed is an error |
| `requires` | Stream prefixes the reader cannot work without. A missing one skips the reader with a reason |
| `unavailable_reason(ctx)` | Override for a dependency a stream test cannot see, such as an optional package |
| `read(ctx)` | Return the sections |
| `checks(ctx)` | Cross-source checks of the reader's own numbers. A failure stops the diagnosis |

`ReaderContext` is built once per run by `build_context`. It always holds the store, the solo pricer
and the instance parallelism. The reconstruction of requests into phases (`timelines`, `steps_`,
`checks`) is built on first use, so a reader that only reads a stream never pays for it. Building it
runs the cross-source checks and fails with `CrossSourceCheckError` if any does not pass, so a reader
never reads a reconstruction known to disagree with the streams. A run that wrote no
`instance_detail` cannot be reconstructed. A reader that reads `timelines` on such a run is skipped
with that reason, and every reader that does not read it still runs.

Registration refuses a duplicate name, an empty `keys`, a key in `RESERVED_KEYS`, and a key another
reader already owns. Two readers cannot silently overwrite a section.

`workflow/analysis/scripts/diagnose.py` runs `DEFAULT_READERS`, which are `attribution`, `headroom`
and `fleet_state`. Pass `readers=[...]` to `build` or `write` to run others, and read
`diagnosis["readers"]` to see which ran and which were skipped.

`solo_lifetime` in `srl.diagnosis` is the primitive a reader builds a per-request counterfactual
from. Adding `line.admit_time` to it gives the time a request would have finished with no contention.

---

## Probes

A probe records an observation the built-in streams lack, as records in its own stream
`probe/<name>`.

```python
from srl.telemetry.probe import Probe, register_probe


@register_probe("reserved_wait")
class ReservedWait(Probe):
    events = ("publish_weights",)

    def sample(self, event, snapshot, emit):
        emit(version=snapshot.train_version, waiting=len(snapshot.pending()))
```

A probe is called after a simulator method returns. The events are the keys of
`srl.telemetry.probe.HOOKS`: `run_engine`, `publish_weights`, `finish_training`, `collect`,
`consume_batch`, `emit_inventory`, `admit_group`, `dispatch_router`, `stage`, `start_training`,
`discard` and `result`. Methods that decide something, such as placing a request or taking a batch,
are deliberately not events.

What keeps a probe from changing the run:

- It receives a `RunSnapshot` whose accessors return frozen copies, never the simulator's own objects.
- It writes only through `emit`, which is bound to its own stream and adds the event name and the
  simulated time. It cannot set those two fields.
- It fires after the original method returns and passes the return value through unchanged.

`RunSnapshot.raw` returns the simulator itself, for an observation the accessors do not cover. Nothing
stops a probe from writing through it. The check is behavioral: a replay with the probe attached must
reproduce the original sweep row on every field `workflow/analysis/scripts/replay.py` gates.

`attach_probes` refuses a run that keeps no real store, because every record would be dropped
without a sign. That covers `store=None`, `telemetry_level="off"`, and a store that
excludes the probe's stream. `replay.run` also errors when an attached probe wrote no record, unless
`allow_silent_probes=True`.

The probes already in the repository are listed in `/apdcephfs_zwfy/share_303760348/lhy/SimRL/srl/diagnosis/probes/README.md`,
and the readers in `/apdcephfs_zwfy/share_303760348/lhy/SimRL/srl/diagnosis/readers/README.md`. Read them before writing
a new one, since a promoted plugin can be used by name.

---

## Figures

A figure is a function taking the `DiagnosisPlotter` and returning the path it wrote.

```python
from srl.visualizer.diagnosis import register_figure


@register_figure("queue_depth", cost="low")
def queue_depth(plotter):
    ...
    return plotter.save(fig, "queue_depth.png")
```

`cost` is `"low"` or `"high"`. `plotter.plot()` draws every low cost figure, `plotter.plot(["name"])`
draws what is named, and `plot_all()` draws everything. `binding_requests` is `"high"` because it
draws one patch per phase and does not finish on a run where requests stay resident for a long time.
`plotter.save` writes a figure and closes it, and `plotter.placeholder` writes a text-only figure for
a stream the run did not produce.
