# Instance Telemetry Split Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the default simulation run write only aggregate instance occupancy, and move the per-request resident snapshot to an opt-in `instance_detail/{id}` stream.

**Architecture:** `SimTelemetry.emit_instance` stops reading the engine's queues unless detail logging is enabled. The aggregate `instance/{id}` record becomes scalars only, matching what a real PSRL run already writes. `srl/diagnosis/timeline.py` becomes the sole reader of the detail stream and fails loudly when it is absent. A new `log_instance_detail` config flag (default false) is threaded from Hydra through `SimConfig` into `SimTelemetry`.

**Tech Stack:** Python 3.12, pytest, Hydra structured config, pybind C++ rollout backend.

## Global Constraints

- Activate the environment before any command:
  `source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh`
- No backward compatibility. Old output directories with `running_len` inside `instance/*` must raise, not fall back.
- No new dependency.
- Tests run with `python -m pytest`.
- Commit after every task; end commit messages with:
  `Co-Authored-By: Claude Code <noreply@anthropic.com>`

---

### Task 1: Split the writer

**Files:**
- Modify: `srl/telemetry/writer.py` (`__init__`, `emit_instance`, `instance_stream_suppressed`)
- Modify: `srl/component/rollout/backend.py:180-186` (docstring only)
- Test: `tests/test_sim_telemetry.py`

**Interfaces:**
- Produces: `SimTelemetry(store, enabled=True, instance_detail=False)`
- Produces: `instance/{id}` records with exactly `t, instance_id, tp, num_running_reqs, num_waiting_reqs, kv_cache_usage`
- Produces: `instance_detail/{id}` records with exactly `t, instance_id, running_len, waiting_len`
- Produces: `instance_stream_suppressed(instance_id)` returns `True` only when neither stream is written

- [ ] **Step 1: Replace the schema test with an aggregate-only test**

In `tests/test_sim_telemetry.py`, replace `test_emit_instance_writes_expected_schema` with:

```python
    def test_emit_instance_writes_aggregate_schema_only(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store)
        inst = _make_instance()
        inst.add_request(_make_request(), 0.0)
        telemetry.emit_instance(inst)
        rows = list(store.iter("instance/0"))
        assert len(rows) == 1
        row = rows[0]
        assert set(row) == {
            "t",
            "instance_id",
            "tp",
            "num_running_reqs",
            "num_waiting_reqs",
            "kv_cache_usage",
        }
        assert row["instance_id"] == 0
        assert row["num_waiting_reqs"] == 1
        assert row["num_running_reqs"] == 0
        assert row["kv_cache_usage"] == 0.0
        assert store.list_streams() == ["instance/0"]
```

- [ ] **Step 2: Add the opt-in detail-stream tests**

Append to `tests/test_sim_telemetry.py`:

```python
class _QueueCounter:
    """A real instance that counts reads of the two engine queues."""

    def __init__(self, inner):
        self._inner = inner
        self.running_reads = 0
        self.waiting_reads = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    @property
    def running(self):
        self.running_reads += 1
        return self._inner.running

    @property
    def waiting(self):
        self.waiting_reads += 1
        return self._inner.waiting


class TestInstanceDetailStream:
    def test_detail_is_opt_in(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store, instance_detail=True)
        inst = _make_instance()
        inst.add_request(_make_request(), 0.0)
        telemetry.emit_instance(inst)
        rows = list(store.iter("instance_detail/0"))
        assert len(rows) == 1
        row = rows[0]
        assert set(row) == {"t", "instance_id", "running_len", "waiting_len"}
        assert row["running_len"] == {}
        assert row["waiting_len"] == {
            "0": {"generated": 0, "target_len": 50, "ctx": 512, "prefilled": 0, "num_aborts": 0}
        }

    def test_aggregate_only_never_reads_the_queues(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store)
        inst = _QueueCounter(_make_instance())
        inst.add_request(_make_request(), 0.0)
        telemetry.emit_instance(inst)
        assert (inst.running_reads, inst.waiting_reads) == (0, 0)
        assert len(list(store.iter("instance/0"))) == 1

    def test_detail_reads_each_queue_once(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        telemetry = SimTelemetry(store, instance_detail=True)
        inst = _QueueCounter(_make_instance())
        inst.add_request(_make_request(), 0.0)
        telemetry.emit_instance(inst)
        assert (inst.running_reads, inst.waiting_reads) == (1, 1)
        assert len(list(store.iter("instance_detail/0"))) == 1

    def test_batching_is_off_while_either_stream_is_written(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        assert SimTelemetry(store).instance_stream_suppressed(0) is False
        assert SimTelemetry(store, instance_detail=True).instance_stream_suppressed(0) is False

        aggregate_excluded = JsonlStore(tmp_path / "other", exclude=("instance",))
        assert SimTelemetry(aggregate_excluded).instance_stream_suppressed(0) is True
        detail_only = SimTelemetry(aggregate_excluded, instance_detail=True)
        assert detail_only.instance_stream_suppressed(0) is False
```

- [ ] **Step 3: Run the new tests and confirm they fail**

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
python -m pytest tests/test_sim_telemetry.py -k "aggregate_schema or InstanceDetailStream" -v
```

Expected: `test_emit_instance_writes_aggregate_schema_only` FAILS on `set(row)` (it contains `total_ctx`, `kv_blocks_used`, `running_len`, `waiting_len`); the detail tests FAIL with `TypeError: __init__() got an unexpected keyword argument 'instance_detail'`.

- [ ] **Step 4: Implement the split in `srl/telemetry/writer.py`**

Replace `__init__` with:

```python
    def __init__(
        self,
        store: JsonlStore | None,
        enabled: bool = True,
        instance_detail: bool = False,
    ):
        self.store = store if enabled else None
        self.instance_detail = instance_detail and self.store is not None
        self._last_instance_key: dict[int, tuple] = {}
        self._last_detail_key: dict[int, tuple] = {}
        self._stats_cursor: dict[int, int] = {}
        self._last_gateway_key: tuple | None = None
        self._last_inventory_key: tuple | None = None
```

Replace `emit_instance` with:

```python
    def emit_instance(self, inst: RolloutBackend) -> None:
        """Log one aggregate occupancy sample for `inst`, and optionally its residents.

        The aggregate record is scalars only. The per-resident maps are the
        expensive part -- on the C++ backend every queue read rebuilds a Python
        list -- and only phase reconstruction reads them, so they go to their
        own opt-in stream.
        """
        aggregate = f"instance/{inst.instance_id}"
        detail = f"instance_detail/{inst.instance_id}"
        want_aggregate = not self._suppressed(aggregate)
        want_detail = self.instance_detail and not self._suppressed(detail)
        if not want_aggregate and not want_detail:
            return

        t = inst.t_local
        kv_used = inst.blocks_used()
        n_running = inst.n_running
        n_waiting = inst.n_waiting

        if want_detail:
            # Read each queue once; every read converts a whole vector on the C++ backend.
            running = inst.running
            waiting = inst.waiting
            gen_fp = tuple((r.rid, r.generated, r.prefilled) for r in (*running, *waiting))
            key = (t, n_running, n_waiting, kv_used, gen_fp)
            if self._last_detail_key.get(inst.instance_id) != key:
                self._last_detail_key[inst.instance_id] = key
                self.store.write(
                    detail,
                    t=t,
                    instance_id=inst.instance_id,
                    running_len=self._req_len_snapshot(running),
                    waiting_len=self._req_len_snapshot(waiting),
                )

        if not want_aggregate:
            return
        # `kv_used` already tracks generation progress, so the per-request
        # fingerprint the detail stream needs adds nothing here.
        key = (t, n_running, n_waiting, kv_used)
        if self._last_instance_key.get(inst.instance_id) == key:
            return
        self._last_instance_key[inst.instance_id] = key
        self.store.write(
            aggregate,
            t=t,
            instance_id=inst.instance_id,
            tp=inst.tp,
            num_running_reqs=n_running,
            num_waiting_reqs=n_waiting,
            kv_cache_usage=kv_used / max(1, inst.kv_blocks),
        )
```

Replace `instance_stream_suppressed` with:

```python
    def instance_stream_suppressed(self, instance_id: int) -> bool:
        """Whether neither per-event occupancy stream is written for `instance_id`."""
        if not self._suppressed(f"instance/{instance_id}"):
            return False
        return not (
            self.instance_detail and not self._suppressed(f"instance_detail/{instance_id}")
        )
```

- [ ] **Step 5: Update the `RolloutComponent` batching docstring**

In `srl/component/rollout/backend.py`, replace the sentence:

```python
        Batching reproduces every committed state and written row except the
        per-event occupancy sample, so it is enabled only where the
        `instance/*` telemetry stream is not written. Fixed for the run: it is
        a property of what is being logged, not of the current state.
```

with:

```python
        Batching reproduces every committed state and written row except the
        per-event occupancy sample, so it is enabled only where neither
        `instance/*` nor `instance_detail/*` is written. Fixed for the run: it
        is a property of what is being logged, not of the current state.
```

- [ ] **Step 6: Run the writer tests**

```bash
python -m pytest tests/test_sim_telemetry.py -v
```

Expected: all PASS.

- [ ] **Step 7: Commit**

```bash
git add srl/telemetry/writer.py srl/component/rollout/backend.py tests/test_sim_telemetry.py
git commit -m "refactor(telemetry): split per-resident detail out of instance/*

instance/* becomes scalar occupancy only; running_len/waiting_len move to
an opt-in instance_detail/* stream so the default run stops rebuilding the
whole fleet snapshot on every committed event.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 2: Plumb `log_instance_detail` through config

**Files:**
- Modify: `srl/simulator/config.py:289` (add field after `log_telemetry`)
- Modify: `srl/config/schema.py:486` (add field after `log_telemetry`)
- Modify: `srl/cli/main.py:596-597`, `:672-673`, `:696-697`
- Modify: `srl/simulator/simulator.py:202`
- Test: `tests/test_telemetry.py`

**Interfaces:**
- Consumes: `SimTelemetry(..., instance_detail=...)` from Task 1
- Produces: `SimConfig.log_instance_detail: bool` (default `False`)
- Produces: Hydra override `log_instance_detail=true`

- [ ] **Step 1: Write the failing integration tests**

In `tests/test_telemetry.py`, change the helper signature:

```python
def _run_with_store(tmp_path, n_instances=2, n_versions=6, log_instance_detail=False):
```

and add `log_instance_detail=log_instance_detail,` inside its `SimConfig(...)` call.

Replace the body of `TestInstanceStream.test_nonempty_per_instance_and_monotonic_time` with:

```python
        store, result, cfg = _run_with_store(tmp_path)
        assert not result.livelocked
        for iid in range(cfg.n_instances):
            rows = list(store.iter(f"instance/{iid}"))
            assert rows, f"instance {iid} has no telemetry rows"
            ts = [r["t"] for r in rows]
            assert ts == sorted(ts), "instance samples must be in non-decreasing time order"
            for r in rows:
                assert set(r) == {
                    "t",
                    "instance_id",
                    "tp",
                    "num_running_reqs",
                    "num_waiting_reqs",
                    "kv_cache_usage",
                }
                assert r["num_running_reqs"] >= 0
                assert r["num_waiting_reqs"] >= 0
                assert 0.0 <= r["kv_cache_usage"] <= 1.0 + 1e-9
```

Replace `test_no_exact_duplicate_consecutive_samples`'s key line with:

```python
            keys = [
                (r["t"], r["num_running_reqs"], r["num_waiting_reqs"], r["kv_cache_usage"])
                for r in rows
            ]
```

Append:

```python
class TestInstanceDetailStream:
    def test_detail_is_absent_by_default(self, tmp_path):
        store, _, cfg = _run_with_store(tmp_path)
        for iid in range(cfg.n_instances):
            assert list(store.iter(f"instance_detail/{iid}")) == []

    def test_detail_rows_appear_when_enabled(self, tmp_path):
        store, _, cfg = _run_with_store(tmp_path, log_instance_detail=True)
        for iid in range(cfg.n_instances):
            rows = list(store.iter(f"instance_detail/{iid}"))
            assert rows, f"instance {iid} has no detail rows"
            for row in rows:
                assert set(row) == {"t", "instance_id", "running_len", "waiting_len"}
                assert row["instance_id"] == iid
                assert isinstance(row["running_len"], dict)
                assert isinstance(row["waiting_len"], dict)
```

- [ ] **Step 2: Run them and confirm they fail**

```bash
python -m pytest tests/test_telemetry.py -k "InstanceStream or InstanceDetailStream" -v
```

Expected: FAIL on the schema set and on the missing `instance_detail` keyword.

- [ ] **Step 3: Add the config field**

In `srl/simulator/config.py`, after the `log_telemetry` field, add:

```python
    log_instance_detail: bool = False
    """Whether to write a per-resident snapshot to `instance_detail/{id}`.

    Off by default. `running_len`/`waiting_len` are read only by
    `srl/diagnosis/timeline.py`, and building them on every committed event is
    most of a default run's wall clock.
    """
```

In `srl/config/schema.py`, after `log_telemetry: bool = True`, add:

```python
    log_instance_detail: bool = False
```

- [ ] **Step 4: Thread it through `main.py` and `Simulator`**

In `srl/cli/main.py`, after `log_agent_turns = cfg.get("log_agent_turns", False)`, add:

```python
    log_instance_detail = cfg.get("log_instance_detail", False)
```

Inside the `SimConfig(...)` call, after `log_agent_turns=log_agent_turns,`, add:

```python
        log_instance_detail=log_instance_detail,
```

In the startup log message, change:

```python
        f"log_telemetry={log_telemetry}."
```

to:

```python
        f"log_telemetry={log_telemetry}, log_instance_detail={log_instance_detail}."
```

In `srl/simulator/simulator.py`, change:

```python
        self.telemetry = SimTelemetry(store, enabled=cfg.log_telemetry)
```

to:

```python
        self.telemetry = SimTelemetry(
            store,
            enabled=cfg.log_telemetry,
            instance_detail=cfg.log_instance_detail,
        )
```

- [ ] **Step 5: Run the integration tests**

```bash
python -m pytest tests/test_telemetry.py -v
```

Expected: all PASS.

- [ ] **Step 6: Commit**

```bash
git add srl/simulator/config.py srl/config/schema.py srl/cli/main.py srl/simulator/simulator.py tests/test_telemetry.py
git commit -m "feat(config): add log_instance_detail, off by default

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3: Point diagnosis at the detail stream

**Files:**
- Modify: `srl/diagnosis/timeline.py` (module docstring, `_instance_streams` → `_detail_streams`, `_engine_phases`)
- Modify: `tests/diagnosis_fixtures.py`
- Test: `tests/test_diagnosis_timeline.py`

**Interfaces:**
- Consumes: `instance_detail/{id}` records from Task 2
- Produces: `request_phases(store)` raises `ValueError` naming `log_instance_detail=true` when no detail stream exists

- [ ] **Step 1: Add the failing test**

Append to `tests/test_diagnosis_timeline.py`:

```python
def test_missing_instance_detail_is_a_loud_error(tmp_path):
    store = run_single_request(tmp_path, instance_detail=False)
    with pytest.raises(ValueError, match="log_instance_detail=true"):
        request_phases(store)
```

- [ ] **Step 2: Run it and confirm it fails**

```bash
python -m pytest tests/test_diagnosis_timeline.py -k missing_instance_detail -v
```

Expected: FAIL with `TypeError: run_single_request() got an unexpected keyword argument 'instance_detail'`.

- [ ] **Step 3: Make the fixtures write detail**

In `tests/diagnosis_fixtures.py`, change the signature of `run_single_request` to:

```python
def run_single_request(tmp_path: Path, instance_detail: bool = True) -> JsonlStore:
```

Add `log_instance_detail=instance_detail,` inside its `SimConfig(...)`, next to `log_telemetry=True,`.

In `run_mixed`, add `log_instance_detail=True,` inside its `SimConfig(...)`, next to `log_telemetry=True,`.

- [ ] **Step 4: Read the detail stream in `timeline.py`**

At the top of `srl/diagnosis/timeline.py`, add:

```python
from itertools import pairwise
```

Replace the module docstring's first paragraph:

```python
The `instance/N` stream records a resident's `generated`, `ctx` and `prefilled`
at every committed change on that instance, so consecutive records bracket an
interval whose kind is decided by the state at its start.
```

with:

```python
The `instance_detail/N` stream records a resident's `generated`, `ctx` and
`prefilled` at every committed change on that instance, so consecutive records
bracket an interval whose kind is decided by the state at its start. A run
without per-resident detail (`log_instance_detail=false`, the default) cannot
be reconstructed and says so.
```

Replace `_instance_streams` with:

```python
_DETAIL_PREFIX = "instance_detail/"


def _detail_streams(store) -> list[str]:
    return [name for name in store.list_streams() if name.startswith(_DETAIL_PREFIX)]
```

In `_engine_phases`, replace:

```python
    for stream in _instance_streams(store):
        records = list(store.iter(stream))
        for earlier, later in zip(records, records[1:]):
```

with:

```python
    streams = _detail_streams(store)
    if not streams:
        raise ValueError(
            "Phase reconstruction reads `instance_detail/*`, but this run wrote none. "
            "Re-run with `log_instance_detail=true`, and do not exclude "
            "`instance_detail` from `log_exclude`."
        )
    for stream in streams:
        for earlier, later in pairwise(store.iter(stream)):
```

- [ ] **Step 5: Run the diagnosis tests**

```bash
python -m pytest tests/test_diagnosis_timeline.py tests/test_diagnosis_plots.py tests/test_diagnosis_critical_path.py tests/test_diagnosis_bounds.py tests/test_diagnosis_fleet.py -v
```

Expected: all PASS. The existing fixtures now produce `instance_detail/*`, so phase reconstruction is unchanged.

- [ ] **Step 6: Commit**

```bash
git add srl/diagnosis/timeline.py tests/diagnosis_fixtures.py tests/test_diagnosis_timeline.py
git commit -m "refactor(diagnosis): reconstruct phases from instance_detail/*

A run without per-resident detail now fails with the knob name instead of
silently producing timelines that hold only router-queue and weight-load
gaps.

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 4: Update the remaining consumers and tests

**Files:**
- Modify: `tests/test_e2e.py:452-467`, `:482-530`
- Modify: `tests/test_plots.py:70-80` (fixture rows only)

**Interfaces:**
- Consumes: aggregate `instance/0` and `instance_detail/0` from Task 2

- [ ] **Step 1: Update the partial-abort helper to read a detail row**

In `tests/test_e2e.py`, replace `_is_partial_abort` with:

```python
def _is_partial_abort(row: dict) -> bool:
    """True when a weight update has just emptied the running queue.

    Keyed on `num_aborts > 0` rather than on `generated > 0`. A weight update
    discards the generated tokens (smg re-dispatches from the original prompt
    instead of continuing the sequence), so a just-aborted waiter is otherwise
    indistinguishable from a freshly admitted one. Takes an `instance_detail`
    row: the maps are the only place an abort is visible, because the aggregate
    `instance` record carries counts only.
    """
    if row["running_len"]:
        return False
    waiting = row["waiting_len"]
    if not waiting:
        return False
    return all(info["prefilled"] == 0 for info in waiting.values()) and any(
        info.get("num_aborts", 0) > 0 for info in waiting.values()
    )
```

- [ ] **Step 2: Enable detail and read it in the test**

In `TestPartialRolloutPublish.test_abort_after_train_and_sync_not_at_train_start`, add `log_instance_detail=True,` to the `SimConfig(...)` call.

After `inst_rows = list(store.iter("instance/0"))`, add:

```python
        detail_rows = list(store.iter("instance_detail/0"))
```

After `assert inst_rows`, add:

```python
        assert detail_rows
```

Replace:

```python
        for row in inst_rows:
            if _is_partial_abort(row):
```

with:

```python
        for row in detail_rows:
            if _is_partial_abort(row):
```

Replace:

```python
            at_end = [r for r in inst_rows if abs(r["t"] - end) < 1e-9]
```

with:

```python
            at_end = [r for r in detail_rows if abs(r["t"] - end) < 1e-9]
```

Leave the `during = [r for r in inst_rows ...]` line unchanged: it reads `num_running_reqs`, which stays on the aggregate stream.

- [ ] **Step 3: Update the synthetic plot fixture rows**

In `tests/test_plots.py`, remove `kv_blocks_used=0, total_ctx=0,` / `kv_blocks_used=20, total_ctx=1024,` / `kv_blocks_used=15, total_ctx=600,` from the three `store.write("instance/0", ...)` calls, leaving:

```python
            "instance/0", t=0.0, instance_id=0, num_running_reqs=0, num_waiting_reqs=2,
            kv_cache_usage=0.0,
```

```python
            "instance/0", t=0.5, instance_id=0, num_running_reqs=2, num_waiting_reqs=0,
            kv_cache_usage=0.2,
```

```python
            "instance/0", t=1.5, instance_id=0, num_running_reqs=1, num_waiting_reqs=0,
            kv_cache_usage=0.15,
```

- [ ] **Step 4: Sweep for any remaining references to the removed fields**

```bash
grep -rn "running_len\|waiting_len\|kv_blocks_used\|total_ctx" tests/ --include=*.py
```

Expected: only `tests/test_sim_telemetry.py` (detail assertions), `tests/test_e2e.py` (detail rows), and unrelated `InstanceLoad(total_ctx=...)` constructions in router tests.

- [ ] **Step 5: Run the full suite**

```bash
python -m pytest tests/ -q
```

Expected: all PASS. If `tests/test_diagnosis_cadence.py` still hits the known `psrl.workers.ps.staleness.api` import error, confirm it is the same pre-existing collection error, not a new one.

- [ ] **Step 6: Commit**

```bash
git add tests/test_e2e.py tests/test_plots.py
git commit -m "test: read partial aborts from instance_detail

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 5: Docs and end-to-end gate

**Files:**
- Modify: `docs/reference/configuration.md:84-87`
- Modify: `docs/pipeline/simulation/outputs.md:52-75`, `:153-163`

**Interfaces:**
- Consumes: everything above

- [ ] **Step 1: Update the configuration reference**

In `docs/reference/configuration.md`, replace:

```markdown
`log_telemetry` and `log_exclude`
: With `log_telemetry=false` nothing is written under `logs/` and no plots are drawn.
  `log_exclude` takes a comma-separated string of stream names or prefixes to skip, for example
  `+log_exclude='instance,rollout_step'`.
```

with:

```markdown
`log_telemetry`, `log_instance_detail` and `log_exclude`
: With `log_telemetry=false` nothing is written under `logs/` and no plots are drawn.
  `log_instance_detail=true` adds the per-resident `running_len`/`waiting_len` maps to
  `instance_detail/{id}`; it is off by default because only phase reconstruction reads them.
  `log_exclude` takes a comma-separated string of stream names or prefixes to skip, for example
  `+log_exclude='instance,rollout_step'`.
```

- [ ] **Step 2: Update the output-directory listing and the stream table**

In `docs/pipeline/simulation/outputs.md`, change the tree entry:

```text
│   └── instance/
│       ├── 0.jsonl
│       └── 1.jsonl
```

to:

```text
│   ├── instance/
│   │   ├── 0.jsonl
│   │   └── 1.jsonl
│   └── instance_detail/          # only with log_instance_detail=true
│       ├── 0.jsonl
│       └── 1.jsonl
```

Add a row to the settings table after the `log_exclude` row:

```markdown
| `log_instance_detail=true` | adds `instance_detail/{id}`: one record per committed instance change carrying `running_len`/`waiting_len`. Required by phase reconstruction; off by default because it is most of a default run's wall clock |
```

Replace the whole `### instance/N.jsonl` section with:

```markdown
### `instance/N.jsonl`: per-instance occupancy

One record per change in instance `N`'s committed state, scalars only. A sample identical to
the previous one in `t_local`, running and waiting counts and blocks used is skipped.

| Field | Meaning |
|---|---|
| `t`, `instance_id`, `tp` | time, instance and its tensor-parallel degree |
| `num_running_reqs`, `num_waiting_reqs` | active batch and engine-side queue |
| `kv_cache_usage` | blocks in use against `rollout.kv_blocks` |

### `instance_detail/N.jsonl`: per-resident state

Written only when `log_instance_detail=true`. One record per committed change, carrying the
same `t` and `instance_id` plus the per-request maps phase reconstruction reads. This is the
only stream that distinguishes an aborted waiter from a freshly admitted one.

| Field | Meaning |
|---|---|
| `running_len`, `waiting_len` | per request id: `generated`, `target_len`, `ctx`, `prefilled`, `num_aborts` |
```

- [ ] **Step 3: Run the end-to-end performance gate**

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
OUTPUT_DIR=/dev/shm/srl_gate_off EXTRA_OVERRIDES="log_telemetry=false" \
  /usr/bin/time -f "off wall=%e rss=%M" bash examples/simulate/verl_aligned.sh
OUTPUT_DIR=/dev/shm/srl_gate_default \
  /usr/bin/time -f "default wall=%e rss=%M" bash examples/simulate/verl_aligned.sh
```

Expected: both print `Consumed: 1280`, `Throughput: 1610.2 tokens/s`, `5 versions in 6414.74s`, and the default wall is at most 2x `off`.

- [ ] **Step 4: Check the log volume and the plotting path**

```bash
du -sh /dev/shm/srl_gate_default/logs
ls /dev/shm/srl_gate_default/logs
python -m srl.cli.plot /dev/shm/srl_gate_default --only instance_load
```

Expected: about 60 MB, no `instance_detail/` directory, and `plots/instance_load.png` is written.

- [ ] **Step 5: Check the detail arm**

```bash
OUTPUT_DIR=/dev/shm/srl_gate_detail EXTRA_OVERRIDES="log_instance_detail=true" \
  bash examples/simulate/verl_aligned.sh
ls /dev/shm/srl_gate_detail/logs/instance_detail
```

Expected: `0.jsonl` and `1.jsonl` exist.

- [ ] **Step 6: Clean up the gate outputs**

```bash
rm -rf /dev/shm/srl_gate_off /dev/shm/srl_gate_default /dev/shm/srl_gate_detail
```

- [ ] **Step 7: Commit**

```bash
git add docs/reference/configuration.md docs/pipeline/simulation/outputs.md
git commit -m "docs: describe instance_detail and the log_instance_detail knob

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Self-review

- Spec coverage: aggregate schema, detail stream, opt-in knob, writer split, diagnosis reader + loud error, streaming pairwise, docs, performance gate — all mapped to Tasks 1-5.
- Type consistency: `instance_detail` is used with the same name in `SimTelemetry.__init__`, `SimConfig`, `SimulateConfig`, `main.py`, and the CLI override; `instance_detail/{id}` is the stream name everywhere.
- No placeholders: every code step contains the code to write.
- Removed fields (`kv_blocks_used`, `total_ctx`) have no remaining consumers outside the tests updated in Tasks 1-4.
