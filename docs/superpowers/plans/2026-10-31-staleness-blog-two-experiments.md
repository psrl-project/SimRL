# Blog Post 2: Measuring Staleness Mechanisms in SimRL — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce `simrl-staleness-blog.zh-CN.md` — the second post in the async-RL staleness series — backed by ~200 fresh simulation points that measure what ten frameworks' staleness knobs actually do under one fixed hardware and workload budget.

**Architecture:** Three layers, bottom-up. (1) SimRL gains a version-count comparison gate, a promoted per-training-batch staleness reducer, and two new NeMo-RL sampler-ladder grids. (2) Those drive eight experiment batches through the existing `sweep.sh` harness at a new `BATCH_SIZE=16` regime. (3) A new figure script in the blog repo reads the finished run directories through `srl.diagnosis.staleness` and redraws every figure in post 3's hand-drawn visual language.

**Tech Stack:** Python 3.12, SimRL (`srl` package, C++ engine backend), pytest, matplotlib 3.11, the blog repo's `MathCanvas` / MathJax / Kalam+LXGW font pipeline, bash sweep harness.

## Global Constraints

- **Conda env is mandatory.** Every Python or simulation command must be preceded by `source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh`. Nothing in this plan runs without it.
- **`MODEL_PATH` must be `/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3-8B`.** The old `/apdcephfs_zwfy/share_303760348/lhy/models/` tree is empty. Task 1 fixes the defaults; until it lands, every simulation fails with `OSError: Repo id must be in the form 'repo_name' or 'namespace/repo_name'`.
- **Regime, identical for every point in Parts II and III:** `BATCH_SIZE=16`, `GROUP_SIZE=8`, `N_VERSIONS=10`, `MAX_OUTPUT_LENGTH=38912`, `TRACE=outputs/workload/qwen3_8b_dapo_38912_tp1/joint.jsonl`, `SIMRL_BACKEND=cpp`, 2 rollout instances TP1, training TP2/PP3/DP1.
- **`SIMRL_BACKEND=cpp` is pinned, never `auto`,** so every point in a sweep comes from one engine.
- **`+log_exclude='instance,rollout_step'` on every run,** and the instance stream deleted after. The shared filesystem is chronically at quota and a sweep that fills it writes truncated traces that look like engine failures.
- **One simulation point costs ~10s wall** (measured: 9.78s for `areal` at `max_head_offpolicyness=1`, batch 16). Startup dominates. Budget sweeps accordingly — the full study is minutes.
- **No backward compatibility.** Remove obsolete paths rather than adding fallbacks or shims (project contract, `AGENTS.md`).
- **Comments carry no measurements and no history.** Numbers and "this used to be X" belong in commit messages and `RESULTS.md`, not in source comments (`.claude/coding-style.md`).
- **Test assertions carry the observed value:** `assert x == y, f"Got {x!r}."` — the convention in `tests/test_diagnosis_staleness.py`.
- **PSRL appears nowhere** in Part II or Part III. It is not introduced until post 3.
- **`JsonlStore` takes the directory that holds the `.jsonl` files, so a finished run is `JsonlStore(run_dir / "logs")`, never `JsonlStore(run_dir)`.** Passing the run root instead silently `mkdir`s an empty directory and then raises a misleading "no consumed trajectories". This matches `srl/cli/staleness_plot.py` and `examples/simulate/staleness_post3/plot_comparison_throughput.py`.
- **Every simulation runs from a pinned worktree, not the working tree.** A concurrent session commits to this branch, including to `srl/cli/main.py`, which every run goes through. A commit landing mid-sweep does not reliably break the sweep -- it can silently mix two code versions across points inside one comparison, and the harness's own gate watches only the engine `.so` md5, so it would not see a Python-side change at all. `examples/simulate/staleness_throughput/pin_worktree.sh` creates it; Tasks 5, 7, 8 and 11 run from its output.
- **Capture the pinned path, then test it, then `cd`.** Never `cd "$(pin_worktree.sh)"`: `cd ""` is a *successful no-op* in bash, so a helper that fails and prints nothing leaves the shell in the unpinned main tree and the sweep runs there with no error. Always `WT="$(... pin_worktree.sh)" || exit 1` then `cd "${WT}"`. The helper also refuses unless `REUSE=false`, since reusing points across pins is itself a way to mix code versions; `blog_part2.env` sets that, which is why it is sourced before the helper runs.
- **Pinning forces a commit-then-run order, and figures come back by hand.** A worktree at `HEAD` contains only committed work, so any grid, cap rule or driver a sweep depends on must be committed *before* the sweep runs, not after it. And `sweep.sh` writes its figure to `<its own checkout>/examples/simulate/staleness_throughput/<preset>/figures/`, which inside the worktree is not the path under review. So each sweep task's shape is: commit the code, pin, run the sweep, copy the figures back into the main checkout, commit the figures as a second commit. Run *data* needs no copying -- `RUN_BASE` resolves under the symlinked `outputs/`, so it lands in the main tree already.
- **The blog tree has no version control.** `/apdcephfs_zwfy/share_303760348/lhy/ft_local/blog` is not a git repository, and the two published posts in the series live there unversioned, so Tasks 12-15 write files and do not commit. Two consequences: nothing there can be recovered with git, and a peer session reported losing unversioned files from this same shared disk earlier today. Treat the figure script and the post as the only copies and do not delete or overwrite an existing one without reading it first.
- **Figure output triple:** every blog figure writes `<name>-blog.png`, `<name>-blog.svg` (text as paths), `<name>-blog.editable.svg`, into `/apdcephfs_zwfy/share_303760348/lhy/ft_local/blog/assets/simrl-staleness/`.

### Canonical simulation env

**Each shell command you run starts a fresh shell. Exports do not survive between
steps.** Every command block that runs a simulation must therefore source the
environment itself; a step that relies on a previous step's exports will silently
run against Hydra's defaults instead of this regime, and produce a valid-looking
run of the wrong experiment.

Task 2 creates `examples/simulate/staleness_throughput/blog_part2.env` holding the
regime. Thereafter, every simulation command block begins with exactly:

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
source examples/simulate/staleness_throughput/blog_part2.env
WT="$(bash examples/simulate/staleness_throughput/pin_worktree.sh)" || exit 1
cd "${WT}"
```

Its contents, as Task 2 writes them:

```bash
export SIMRL_BACKEND=cpp CUDA_VISIBLE_DEVICES=0
export BATCH_SIZE=16 GROUP_SIZE=8 N_VERSIONS=10 MAX_OUTPUT_LENGTH=38912
export TRACE=/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/workload/qwen3_8b_dapo_38912_tp1/joint.jsonl
export REUSE=false MAX_PARALLEL=16
```

`MODEL_PATH` is deliberately absent: Task 1 fixed the runners' own defaults, so a
run that needs an override is a regression worth noticing rather than papering over.

## File Structure

**SimRL — modified:**
- `examples/simulate/psrl_aligned.sh:29` — `MODEL_PATH` default.
- `examples/simulate/verl_aligned.sh` — `MODEL_PATH` default.
- `examples/simulate/staleness_throughput/common.sh:30` — `BATCH_SIZE` 8 → 16.
- `examples/simulate/staleness_throughput/nemo_rl/grid.sh`, `nemo_rl_in_order/grid.sh` — stale `BATCH_SIZE=32` prose in comments.
- `srl/diagnosis/staleness.py` — add `consumed_by_step()`, add `n_versions` to `StalenessBreakdown`, extend `check_same_consumption`.
- `srl/diagnosis/__init__.py` — export `consumed_by_step`.
- `srl/visualizer/staleness_sweep.py:53-71` — two `_CAP_RULES` entries.
- `examples/simulate/staleness_post3/plot_correctness_grid.py` — drop its private `load_consumed`, call the promoted reducer.
- `examples/simulate/staleness_throughput/README.md` — the orange-line claim.
- `docs/superpowers/specs/2026-10-23-staleness-throughput-sweep-design.md` — same claim.
- `examples/simulate/staleness_throughput/RESULTS.md` — regenerated.
- `tests/test_diagnosis_staleness.py` — new tests.
- `tests/test_staleness_sweep_plot.py` — new cap-rule test, and its two `StalenessBreakdown` fixtures gain `n_versions`.

**SimRL — created:**
- `examples/simulate/staleness_throughput/nemo_rl_ready_first/grid.sh`
- `examples/simulate/staleness_throughput/nemo_rl_weight_fifo/grid.sh`
- `examples/simulate/staleness_post2/run_matched_staleness.sh` — drives the matched-achieved-staleness points for III-4.
- `examples/simulate/staleness_post2/README.md`

**Blog repo — created** (under `/apdcephfs_zwfy/share_303760348/lhy/ft_local/blog/`):
- `scripts/draw_simrl_experiments.py` — all figures, sharing post 3's style layer.
- `assets/simrl-staleness/` — figure output.
- `simrl-staleness-blog.zh-CN.md` — the post.

---

### Task 1: Unblock the simulation runners

The model checkpoint tree moved. Both runner scripts still default to the empty old path, so every simulation in this plan fails before it starts.

**Files:**
- Modify: `examples/simulate/psrl_aligned.sh:29`
- Modify: `examples/simulate/verl_aligned.sh` (the `MODEL_PATH=` default line)

**Interfaces:**
- Produces: working `bash examples/simulate/psrl_aligned.sh` with no `MODEL_PATH` in the environment. Every later experiment task depends on this.

- [ ] **Step 1: Confirm the failure and the fix target**

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
ls /apdcephfs_zwfy/share_303760348/lhy/models/ ; echo "old exit=$?"
ls -d /apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3-8B ; echo "new exit=$?"
grep -n 'MODEL_PATH="${MODEL_PATH' examples/simulate/psrl_aligned.sh examples/simulate/verl_aligned.sh
```

Expected: old path lists nothing, new path resolves, two `grep` hits both naming `share_303760348/lhy/models/Qwen3-8B`.

- [ ] **Step 2: Reproduce the failing run**

```bash
export SIMRL_BACKEND=cpp CUDA_VISIBLE_DEVICES=0
export OUTPUT_DIR=/tmp/task1_before POLICY=areal
export BATCH_SIZE=16 GROUP_SIZE=8 N_VERSIONS=10 MAX_OUTPUT_LENGTH=38912
export TRACE=/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/workload/qwen3_8b_dapo_38912_tp1/joint.jsonl
export EXTRA_OVERRIDES="policy.max_head_offpolicyness=1 +log_exclude='instance,rollout_step'"
rm -rf "$OUTPUT_DIR"
bash examples/simulate/psrl_aligned.sh 2>&1 | tail -3
```

Expected: FAIL with `OSError: Repo id must be in the form 'repo_name' or 'namespace/repo_name': '/apdcephfs_zwfy/share_303760348/lhy/models/Qwen3-8B'`.

- [ ] **Step 3: Repoint both defaults**

In `examples/simulate/psrl_aligned.sh`, line 29:

```bash
MODEL_PATH="${MODEL_PATH:-/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3-8B}"
```

Apply the identical replacement to the `MODEL_PATH="${MODEL_PATH:-...}"` line in `examples/simulate/verl_aligned.sh`.

Scope note: roughly sixty other files under `deprecated/`, `notes/`, `.superpowers/`, and `examples/profile/` still carry the old path. They are historical records and profiling configs this plan does not execute. Leave them alone — this task fixes only the two scripts the plan runs.

- [ ] **Step 4: Verify the run now succeeds**

```bash
unset MODEL_PATH
export OUTPUT_DIR=/tmp/task1_after
rm -rf "$OUTPUT_DIR"
bash examples/simulate/psrl_aligned.sh 2>&1 | grep -E "Simulation complete|Throughput"
```

Expected: PASS, `Simulation complete: 10 versions in 6810.36s` and `Throughput: 1915.7 tokens/s`. The span and throughput must match these values exactly — they are this regime's `areal` knob=1 point and later tasks compare against them.

- [ ] **Step 5: Commit**

```bash
git add examples/simulate/psrl_aligned.sh examples/simulate/verl_aligned.sh
git commit -m "fix(simulate): repoint runner MODEL_PATH defaults at the live checkpoint tree"
```

---

### Task 2: Move the sweep regime to BATCH_SIZE=16

Post 3 measures at 16 prompt groups per training step. Aligning post 2 to it is what lets a reader carry numbers between the two posts.

**Files:**
- Modify: `examples/simulate/staleness_throughput/common.sh:30`
- Create: `examples/simulate/staleness_throughput/blog_part2.env`
- Modify: `examples/simulate/staleness_throughput/nemo_rl/grid.sh`
- Modify: `examples/simulate/staleness_throughput/nemo_rl_in_order/grid.sh`

**Interfaces:**
- Consumes: Task 1's working runners.
- Produces: `BATCH_SIZE=16` as the default regime for every grid under `staleness_throughput/`, and a sourceable `blog_part2.env` every later task's command blocks begin with.

- [ ] **Step 1: Write the failing check**

Create `/tmp/task2_check.sh`:

```bash
#!/usr/bin/env bash
# The regime's batch size, and the two batch-derived pins that must track it.
set -euo pipefail
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL/examples/simulate/staleness_throughput
source ./common.sh
echo "BATCH_SIZE=${BATCH_SIZE}"
[[ "${BATCH_SIZE}" == "16" ]] || { echo "FAIL: BATCH_SIZE is ${BATCH_SIZE}, want 16"; exit 1; }

# nemo_rl's admission window is min(inflight, buffered, gate_window*BATCH_SIZE).
# Its pins must exceed the widest swept gate_window (5) times BATCH_SIZE.
nemo_pin=$((BATCH_SIZE * 6))
(( nemo_pin > 5 * BATCH_SIZE )) || { echo "FAIL: nemo pin ${nemo_pin} does not clear 5x batch"; exit 1; }
echo "nemo pin=${nemo_pin}"

# slime.validate() asserts threshold >= batch_size, where threshold is
# max(1, server_concurrency*N_INSTANCES/GROUP_SIZE) * group_prefetch_factor.
sc=$((BATCH_SIZE * GROUP_SIZE / N_INSTANCES))
threshold=$(( (sc * N_INSTANCES / GROUP_SIZE) * 1 ))
(( threshold >= BATCH_SIZE )) || { echo "FAIL: slime threshold ${threshold} < batch ${BATCH_SIZE}"; exit 1; }
echo "slime server_concurrency=${sc} threshold@factor1=${threshold}"
echo PASS
```

- [ ] **Step 2: Run it to verify it fails**

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
bash /tmp/task2_check.sh
```

Expected: FAIL with `FAIL: BATCH_SIZE is 8, want 16`.

- [ ] **Step 3: Move the regime**

In `examples/simulate/staleness_throughput/common.sh`, line 30:

```bash
export BATCH_SIZE="${BATCH_SIZE:-16}"
```

Then replace the header comment's last paragraph (currently lines 13-16, the one explaining the choice of 8) with:

```bash
# BATCH_SIZE and N_VERSIONS are not transcribed from the real run: that run's
# batch_size=32 was chosen there to keep the KV cache under pressure, which is
# not this study's question. 16 and 10 match the Reserve-Occupy post's own
# regime, so results carry between the two posts.
```

- [ ] **Step 4: Strip the stale batch-size prose from the two NeMo-RL grids**

Both grid comments argue their pins against a `BATCH_SIZE=32` that the regime never used, and quote per-point outcomes. The pins themselves are formulas and stay as they are. In `nemo_rl/grid.sh`, replace the whole comment block above `PRESET=nemo_rl` with:

```bash
# NeMo-RL: `sampler` must be pinned to windowed. Under the default in_order,
# horizon reads max_lookahead_versions instead and the L2 cancel never runs, so
# sweeping max_staleness_versions would move nothing.
# 0 is excluded: the windowed gate never opens at that value, livelocking the run.
#
# max_inflight_prompts and max_buffered_rollouts are pinned to scale with
# BATCH_SIZE rather than left at their class defaults.
# NeMoRLPolicyConfig.ingress_window_groups shows the effective admission window
# is min(max_inflight_prompts, max_buffered_rollouts, gate_window * BATCH_SIZE),
# so an absolute constant becomes the binding term at some BATCH_SIZE and
# silently flattens the figure to the synchronous floor at every swept value.
# *6 clears the widest swept window (5) at any BATCH_SIZE.
```

In `nemo_rl_in_order/grid.sh`, replace the whole comment block above `PRESET=nemo_rl` with:

```bash
# NeMo-RL: the in_order sampler, exact-match admission reserved per step.
# Uses max_lookahead_versions instead of max_staleness_versions -- windowed's
# own knob does nothing here (see nemo_rl/grid.sh). 0 is excluded on the same
# pattern as windowed's own floor: dispatch_index starts equal to
# train_version, so a zero lookahead blocks admission from the first tick.
#
# Both pool pins scale with BATCH_SIZE for the reason nemo_rl/grid.sh gives.
# The real source's InOrderSampler.required_buffer_capacity wants
# groups_per_step * (lookahead + 1) and its validator refuses a config that
# under-provisions it, so *6 reproduces a configuration the real system would
# actually start.
```

- [ ] **Step 4b: Create the sourceable regime file**

Every later task's simulation command blocks source this, because each shell command runs in a fresh shell and a step that inherits nothing silently runs Hydra's defaults instead of this regime.

`examples/simulate/staleness_throughput/blog_part2.env`:

```bash
# The regime blog post 2's experiments are measured in, as one sourceable file.
#
# `common.sh` already carries these as overridable defaults for the sweep
# harness, but the post's own ad-hoc runs and its one-off drivers do not go
# through `sweep.sh`, and a shell that inherits nothing runs Hydra's defaults
# instead -- a valid-looking run of a different experiment. Sourcing this is
# how a command block states which regime it meant.
#
# MODEL_PATH is deliberately absent: the runner scripts' own defaults are
# correct, so a run that needs an override is a regression worth noticing.
export SIMRL_BACKEND=cpp CUDA_VISIBLE_DEVICES=0
export BATCH_SIZE=16 GROUP_SIZE=8 N_VERSIONS=10 MAX_OUTPUT_LENGTH=38912
export TRACE=/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/workload/qwen3_8b_dapo_38912_tp1/joint.jsonl
export REUSE=false MAX_PARALLEL=16
```

Verify it agrees with `common.sh` rather than drifting from it:

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
( source examples/simulate/staleness_throughput/blog_part2.env
  source examples/simulate/staleness_throughput/common.sh
  echo "BATCH_SIZE=$BATCH_SIZE GROUP_SIZE=$GROUP_SIZE N_VERSIONS=$N_VERSIONS"
  echo "MAX_OUTPUT_LENGTH=$MAX_OUTPUT_LENGTH"
  echo "TRACE=$TRACE" )
```

Expected: `BATCH_SIZE=16 GROUP_SIZE=8 N_VERSIONS=10`, `MAX_OUTPUT_LENGTH=38912`, and the `qwen3_8b_dapo_38912_tp1` trace. `common.sh` uses `${VAR:-default}` throughout, so sourcing it after the env file must not change any value — a changed value means the two have drifted.

- [ ] **Step 5: Run the check to verify it passes**

```bash
bash /tmp/task2_check.sh
```

Expected: PASS, printing `BATCH_SIZE=16`, `nemo pin=96`, `slime server_concurrency=64 threshold@factor1=16`.

- [ ] **Step 6: Commit**

```bash
git add examples/simulate/staleness_throughput/common.sh \
        examples/simulate/staleness_throughput/blog_part2.env \
        examples/simulate/staleness_throughput/nemo_rl/grid.sh \
        examples/simulate/staleness_throughput/nemo_rl_in_order/grid.sh
git commit -m "feat(simulate): move the staleness sweep regime to BATCH_SIZE=16"
```

---

### Task 3: Promote the per-training-batch staleness reducer

Part III-1 needs the staleness composition of each training batch. That reduction exists only inside a post-3 plotting script under `examples/`. Both posts' figures should read one implementation.

**Files:**
- Modify: `srl/diagnosis/staleness.py`
- Modify: `srl/diagnosis/__init__.py`
- Modify: `examples/simulate/staleness_post3/plot_correctness_grid.py`
- Test: `tests/test_diagnosis_staleness.py`

**Interfaces:**
- Produces: `consumed_by_step(store: JsonlStore) -> dict[int, dict[int, int]]`, mapping `consume_version` to `{staleness_true: trajectory_count}`. Used by Task 13's III-1 figure and by `plot_correctness_grid.py`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_diagnosis_staleness.py`:

```python
# Two training steps. Step 0 consumed two trajectories at staleness 0; step 1
# consumed one at 0 and two at 2. A drop row must not reach the composition.
STEP_ROWS = [
    dict(event="consume", t=10.0, consume_version=0, staleness_true=0, generated=100),
    dict(event="consume", t=11.0, consume_version=0, staleness_true=0, generated=100),
    dict(event="consume", t=20.0, consume_version=1, staleness_true=0, generated=100),
    dict(event="consume", t=21.0, consume_version=1, staleness_true=2, generated=100),
    dict(event="consume", t=22.0, consume_version=1, staleness_true=2, generated=100),
    dict(event="drop", t=23.0, consume_version=1, drop_reason="l3_stale", generated=50),
]


def test_consumed_by_step_counts_trajectories_per_version_and_level(tmp_path):
    per_step = consumed_by_step(_store(tmp_path, STEP_ROWS))
    assert per_step == {0: {0: 2}, 1: {0: 1, 2: 2}}, f"Got {per_step!r}."


def test_consumed_by_step_excludes_discards(tmp_path):
    per_step = consumed_by_step(_store(tmp_path, STEP_ROWS))
    assert sum(sum(c.values()) for c in per_step.values()) == 5, (
        "A dropped trajectory never entered a training batch and must not be counted."
    )


def test_consumed_by_step_skips_a_consume_row_with_no_staleness(tmp_path):
    rows = [*STEP_ROWS, dict(event="consume", t=30.0, consume_version=2, generated=100)]
    per_step = consumed_by_step(_store(tmp_path, rows))
    assert 2 not in per_step, f"Got {per_step!r}."


def test_consumed_by_step_on_a_run_with_no_consume_rows_is_empty(tmp_path):
    rows = [dict(event="drop", t=5.0, drop_reason="l3_stale", generated=10)]
    assert consumed_by_step(_store(tmp_path, rows)) == {}, "An empty run has no composition."
```

Extend the existing import block at the top of the same file to:

```python
from srl.diagnosis.staleness import (
    StalenessBreakdown,
    check_same_consumption,
    consumed_by_step,
    staleness_breakdown,
)
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
pytest tests/test_diagnosis_staleness.py -v 2>&1 | tail -20
```

Expected: FAIL at collection with `ImportError: cannot import name 'consumed_by_step'`.

- [ ] **Step 3: Implement the reducer**

Append to `srl/diagnosis/staleness.py`:

```python
def consumed_by_step(store: JsonlStore) -> dict[int, dict[int, int]]:
    """Each training batch's staleness composition, in trajectory counts.

    The per-batch counterpart of `staleness_breakdown`: where that reduces a
    whole run to one stacked bar of token rates, this keeps one bar per
    training step and counts trajectories, so a bound that holds on average
    but is violated by individual batches is visible.

    A `consume` row with no recorded `staleness_true` is skipped rather than
    counted at zero, matching `staleness_breakdown`. Discards are excluded
    entirely: they never entered a training batch.

    Args:
        store (JsonlStore): A finished run's log store.

    Returns:
        dict[int, dict[int, int]]: `consume_version` to `staleness_true` to
            the number of trajectories consumed at that level in that batch.
    """
    per_step: dict[int, dict[int, int]] = {}
    for row in store.iter("request"):
        if row.get("event") != "consume":
            continue
        staleness = row.get("staleness_true")
        if staleness is None:
            continue
        level = per_step.setdefault(int(row["consume_version"]), {})
        level[int(staleness)] = level.get(int(staleness), 0) + 1
    return per_step
```

- [ ] **Step 4: Export it**

In `srl/diagnosis/__init__.py`, change the staleness import to:

```python
from .staleness import (
    StalenessBreakdown,
    check_same_consumption,
    consumed_by_step,
    staleness_breakdown,
)
```

and add `"consumed_by_step",` to `__all__`, beside `"check_same_consumption",`.

Then extend the module docstring's entry-point sentence so `staleness_breakdown` is no longer the only staleness entry named:

```python
`staleness_breakdown` for the staleness composition of a whole run,
`consumed_by_step` for the same composition per training batch, and
```

- [ ] **Step 5: Run the tests to verify they pass**

```bash
pytest tests/test_diagnosis_staleness.py -v 2>&1 | tail -20
```

Expected: PASS, all tests including the four new ones.

- [ ] **Step 6: Rewire the post-3 plotter onto the promoted reducer**

In `examples/simulate/staleness_post3/plot_correctness_grid.py`, delete the `load_consumed` function and the now-unused `json` / `Counter` / `defaultdict` imports, and add:

```python
from srl.diagnosis.staleness import consumed_by_step  # noqa: E402
from srl.telemetry.store import JsonlStore  # noqa: E402
```

In `main()`, replace the two lines that read the logs directory:

```python
        per_step = consumed_by_step(JsonlStore(args.root / f"eta_{eta}" / "logs"))
```

`plot_panel` already treats its `per_step` values as mappings with `.get`, `.values()` and iteration, so it needs no change when `Counter` becomes `dict`.

- [ ] **Step 7: Verify the rewired plotter still reproduces post 3's figure**

```bash
python examples/simulate/staleness_post3/plot_correctness_grid.py \
  --root outputs/simulate/blog_part3/correctness_between \
  --out /tmp/task3_grid.svg --batch-size 16 --n-versions 100 2>&1 | tail -10
```

Expected: six `eta=N: ... (OK)` lines and `All eta points verified (height constant + max staleness <= eta): True`.

- [ ] **Step 8: Commit**

```bash
git add srl/diagnosis/staleness.py srl/diagnosis/__init__.py \
        tests/test_diagnosis_staleness.py \
        examples/simulate/staleness_post3/plot_correctness_grid.py
git commit -m "feat(diagnosis): promote the per-training-batch staleness reducer out of examples"
```

---

### Task 4: Gate comparisons on equal training-version counts

`check_same_consumption` compares trajectory counts only. A livelocked point stops early, consumes the same trajectories, and scores arbitrarily well on a rate — which is exactly the hole prime-rl's loose `target_lag` falls through, and Part III-4 compares across frameworks where it matters most.

**Files:**
- Modify: `srl/diagnosis/staleness.py`
- Test: `tests/test_diagnosis_staleness.py`
- Test: `tests/test_staleness_sweep_plot.py:24,31` — its `LOOSE` and `TIGHT` fixtures construct `StalenessBreakdown` directly and must gain the new field. These two plus `tests/test_diagnosis_staleness.py`'s `_bd` are the only construction sites outside `staleness_breakdown` itself; verify with `grep -rn "StalenessBreakdown(" --include="*.py" .` before finishing.

**Interfaces:**
- Consumes: Task 3's module.
- Produces: `StalenessBreakdown.n_versions: int` (count of distinct `version` values in the run's `train` stream) and a `check_same_consumption` that refuses unequal version counts. `StalenessBreakdown`'s constructor signature gains `n_versions` as its sixth field, which Task 11's driver and Task 13/14's figures construct against.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_diagnosis_staleness.py`:

```python
def test_n_versions_counts_distinct_training_versions(tmp_path):
    root = tmp_path / "versions_logs"
    store = JsonlStore(root, overwrite=True)
    store.write("request", event="consume", t=10.0, staleness_true=0, generated=100)
    store.write("train", t=10.0, start=0.0, end=10.0, version=0)
    store.write("train", t=20.0, start=10.0, end=20.0, version=1)
    store.close()
    bd = staleness_breakdown(JsonlStore(root))
    assert bd.n_versions == 2, f"Got {bd.n_versions!r}."


def test_n_versions_is_zero_when_no_training_step_finished(tmp_path):
    bd = staleness_breakdown(_store(tmp_path, ROWS))
    assert bd.n_versions == 0, f"Got {bd.n_versions!r}."


def test_the_gate_refuses_a_point_that_finished_fewer_versions():
    """A livelocked point ends early, so its rate is computed over a shorter span."""
    full = StalenessBreakdown(
        span=10.0, n_consumed=64, consumed_tokens={0: 10},
        wasted_tokens={}, reprefill_tokens=0, n_versions=10,
    )
    short = StalenessBreakdown(
        span=2.0, n_consumed=64, consumed_tokens={0: 10},
        wasted_tokens={}, reprefill_tokens=0, n_versions=2,
    )
    with pytest.raises(ValueError, match="finished different training version counts"):
        check_same_consumption([("full", full), ("short", short)])
```

Then give the existing `_bd` helper the new field, so the two gate tests below it keep passing:

```python
def _bd(n_consumed, n_versions=10):
    return StalenessBreakdown(
        span=10.0,
        n_consumed=n_consumed,
        consumed_tokens={0: 10},
        wasted_tokens={},
        reprefill_tokens=0,
        n_versions=n_versions,
    )
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
pytest tests/test_diagnosis_staleness.py -v 2>&1 | tail -25
```

Expected: FAIL with `TypeError: StalenessBreakdown.__init__() got an unexpected keyword argument 'n_versions'`.

- [ ] **Step 3: Add the field**

In `srl/diagnosis/staleness.py`, add to the `StalenessBreakdown` docstring's `Args` block, after the `reprefill_tokens` entry:

```python
        n_versions (int): Training steps the run finished, counted as distinct
            `version` values in its `train` stream. Zero for a run that
            finished none. Compared across a comparison's points, because a
            rate computed over a run that stopped early is not commensurable
            with one that ran to completion.
```

and declare it as the last field, after `reprefill_tokens: int`:

```python
    n_versions: int
```

- [ ] **Step 4: Populate it**

In `staleness_breakdown`, replace the `train` stream loop with one that also collects versions:

```python
    # The last training step force-advances the clock to its own end even when
    # rollout has already drained and writes no further request row, so the
    # request stream alone can understate the run's true span.
    versions: set[int] = set()
    for row in store.iter("train"):
        span = max(span, float(row.get("end", 0.0) or 0.0))
        version = row.get("version")
        if version is not None:
            versions.add(int(version))
```

and pass it in the returned constructor, after `reprefill_tokens=reprefill,`:

```python
        n_versions=len(versions),
```

- [ ] **Step 5: Extend the gate**

In `check_same_consumption`, after the existing trajectory-count check, add:

```python
    version_counts = {bd.n_versions for _, bd in points}
    if len(version_counts) > 1:
        detail = ", ".join(f"{label}: {bd.n_versions}" for label, bd in points)
        raise ValueError(f"Points finished different training version counts: {detail}.")
```

and extend its docstring's `Raises` block to:

```python
    Raises:
        ValueError: If the consumed trajectory counts disagree, or if the
            points finished different numbers of training versions. The
            second catches a livelocked point, which stops early and so
            earns its rate over a shorter span.
```

- [ ] **Step 5b: Give the sweep-plot fixtures the new field**

`tests/test_staleness_sweep_plot.py` constructs `StalenessBreakdown` directly at lines 24 and 31, so it fails to import otherwise. Add `n_versions=10,` as the last argument to both the `LOOSE` and `TIGHT` literals. Both stand for complete runs, so 10 keeps them comparable under the new gate.

- [ ] **Step 6: Run the tests to verify they pass**

```bash
pytest tests/test_diagnosis_staleness.py tests/test_staleness_sweep_plot.py -v 2>&1 | tail -25
```

Expected: PASS, all tests in both files.

- [ ] **Step 7: Verify nothing downstream broke**

```bash
pytest tests/test_diagnosis_staleness.py tests/test_staleness_sweep_plot.py tests/test_diagnosis_plots.py -q 2>&1 | tail -5
grep -rn "StalenessBreakdown(" --include="*.py" . | grep -v srl/diagnosis/staleness.py
srl-staleness-plot outputs/simulate/staleness_throughput/areal/points.tsv \
  --primary-label "AReaL max_head_offpolicyness" --out /tmp/task4_areal.png 2>&1 | tail -12
```

Expected: tests PASS; the `grep` lists only the three test-fixture sites already updated (`tests/test_diagnosis_staleness.py`'s `_bd`, and `tests/test_staleness_sweep_plot.py`'s `LOOSE` and `TIGHT`) — a fourth site means a construction call was missed; `srl-staleness-plot` prints its six-point table and writes the figure. The old batch-8 runs all finished 10 versions, so the new gate must not fire. If it does fire here, a point in that directory livelocked and the plan's Task 7 re-run supersedes it — record which point and continue.

- [ ] **Step 8: Commit**

```bash
git add srl/diagnosis/staleness.py tests/test_diagnosis_staleness.py tests/test_staleness_sweep_plot.py
git commit -m "feat(diagnosis): refuse a comparison whose points finished unequal version counts"
```

---

### Task 5: Add the NeMo-RL sampler-ladder grids

Part III-3's primary ablation. One policy class, one knob, and `_gate_window()` returns the same value for all three samplers, so L1 is byte-identical across the ladder: `weight_fifo − ready_first` isolates L3, `windowed − weight_fifo` isolates L2.

**Files:**
- Create: `examples/simulate/staleness_throughput/pin_worktree.sh`
- Create: `examples/simulate/staleness_throughput/nemo_rl_ready_first/grid.sh`
- Create: `examples/simulate/staleness_throughput/nemo_rl_weight_fifo/grid.sh`
- Modify: `srl/visualizer/staleness_sweep.py:53-71`
- Test: `tests/test_staleness_sweep_plot.py` — the file that already covers `staleness_cap` and `_CAP_RULES`. It uses bare asserts, not the `f"Got {x!r}."` style of `tests/test_diagnosis_staleness.py`; match the file you are editing.

**Interfaces:**
- Consumes: Task 2's regime.
- Produces: two sweepable preset directories, and `_CAP_RULES` entries for the labels `"NeMo-RL (ready_first) max_staleness_versions"` (value `None`) and `"NeMo-RL (weight_fifo) max_staleness_versions"` (value `("x", 0)`).

- [ ] **Step 1: Write the failing test**

Append to `tests/test_staleness_sweep_plot.py`, which already imports `staleness_cap` at its top:

```python
def test_the_nemo_rl_ladder_labels_carry_their_own_cap_rules():
    """A label absent from _CAP_RULES silently disables the exceedance marker."""
    # weight_fifo filters by version at sampling, so its knob is a real ceiling.
    assert staleness_cap("NeMo-RL (weight_fifo) max_staleness_versions", "", "3") == 3
    # ready_first takes whatever finished first and never filters, so the knob
    # is an admission quota only. No ceiling exists to exceed.
    assert staleness_cap("NeMo-RL (ready_first) max_staleness_versions", "", "3") is None
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
pytest tests/test_staleness_sweep_plot.py::test_the_nemo_rl_ladder_labels_carry_their_own_cap_rules -v 2>&1 | tail -12
```

Expected: FAIL — `staleness_cap` returns `None` for the `weight_fifo` label, because an absent key yields no cap.

- [ ] **Step 3: Add the two cap rules**

In `srl/visualizer/staleness_sweep.py`, inside `_CAP_RULES`, immediately after the `"NeMo-RL (in_order) max_lookahead_versions": ("x", -1),` line:

```python
    "NeMo-RL (weight_fifo) max_staleness_versions": ("x", 0),
    # ready_first takes the first finished group and never filters by version,
    # so its knob is an admission quota with no ceiling to exceed.
    "NeMo-RL (ready_first) max_staleness_versions": None,
```

- [ ] **Step 4: Run the test to verify it passes**

```bash
pytest tests/test_staleness_sweep_plot.py::test_the_nemo_rl_ladder_labels_carry_their_own_cap_rules -v 2>&1 | tail -8
```

Expected: PASS.

- [ ] **Step 4b: Build the pinned-worktree helper**

Four tasks' simulations run from this, for the reason in Global Constraints. Validated by me before this task was written: a run from such a worktree imports `srl` from the worktree rather than the working tree, and reproduces the regime's reference point exactly.

`examples/simulate/staleness_throughput/pin_worktree.sh`:

```bash
#!/usr/bin/env bash
# Print the path of a worktree pinned at HEAD, creating it if needed.
#
# Simulations run from here rather than the working tree, so that a commit
# landing while a sweep is in flight cannot change the code underneath it.
# The risk is not a crash: a sweep whose points come from two code versions
# still finishes and still prints throughputs, and `sweep.sh`'s own gate
# checks the engine `.so` md5 only, so a Python-side change passes it.
#
# `outputs/` is symlinked rather than copied: it is gitignored, so a fresh
# worktree has neither the workload traces nor the fitted cost artifacts a
# run needs, and run data belongs in one place regardless of which checkout
# produced it.
set -euo pipefail

MAIN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
HEAD_SHA="$(git -C "${MAIN_DIR}" rev-parse --short HEAD)"
WORKTREE="${PIN_BASE:-/tmp/simrl-pinned}-${HEAD_SHA}"

if [[ ! -d "${WORKTREE}/srl" ]]; then
    rm -rf "${WORKTREE}"
    git -C "${MAIN_DIR}" worktree add --detach "${WORKTREE}" HEAD >&2
fi
ln -sfn "${MAIN_DIR}/outputs" "${WORKTREE}/outputs"

# The engine is a tracked binary, so the worktree carries its own copy. A
# mismatch means the checkout is not the build the main tree is running.
main_so="$(md5sum "${MAIN_DIR}"/srl/_engine_cpp*.so | cut -d" " -f1)"
pinned_so="$(md5sum "${WORKTREE}"/srl/_engine_cpp*.so | cut -d" " -f1)"
if [[ "${main_so}" != "${pinned_so}" ]]; then
    echo "Engine .so differs between ${MAIN_DIR} and ${WORKTREE}." >&2
    exit 1
fi

echo "${WORKTREE}"
```

Verify it, and that a run from it reproduces the regime's reference point:

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
chmod +x examples/simulate/staleness_throughput/pin_worktree.sh
WT="$(bash examples/simulate/staleness_throughput/pin_worktree.sh)"
echo "pinned at: ${WT}"
cd "${WT}"
python -c "import srl, pathlib; print('srl from:', pathlib.Path(srl.__file__).parent)"
source examples/simulate/staleness_throughput/blog_part2.env
OUTPUT_DIR=/tmp/pin_ref POLICY=areal \
  EXTRA_OVERRIDES="policy.max_head_offpolicyness=1 +log_exclude='instance,rollout_step'" \
  bash examples/simulate/psrl_aligned.sh 2>&1 | grep -E "Simulation complete|Throughput"
```

Expected: `srl from:` names a path under the worktree, **not** `/apdcephfs_zwfy/share_303760348/lhy/SimRL/srl`; and the run prints exactly `Simulation complete: 10 versions in 6810.36s` and `Throughput: 1915.7 tokens/s`. A different span means the pinned checkout is not equivalent to the working tree — stop and report rather than proceeding.

- [ ] **Step 5: Create the `weight_fifo` grid**

`examples/simulate/staleness_throughput/nemo_rl_weight_fifo/grid.sh`:

```bash
# NeMo-RL: the weight_fifo sampler, the ladder's middle rung.
# `_gate_window()` returns max_staleness_versions for every sampler except
# in_order, so this preset's L1 is identical to nemo_rl/ (windowed) and to
# nemo_rl_ready_first/. It filters by earliest generation version at sampling
# (L3) but runs no cancel at publish (no L2), so the difference from
# ready_first isolates L3 and the difference from windowed isolates L2.
#
# weight_fifo takes the oldest eligible version first and waits rather than
# backfilling from a newer one, so it cannot mix versions the way windowed can.
#
# Both pool pins scale with BATCH_SIZE for the reason nemo_rl/grid.sh gives.
# 0 is excluded on the same gate-never-opens floor as the rest of the ladder.
PRESET=nemo_rl
PRIMARY_KNOB=policy.max_staleness_versions
PRIMARY_VALUES=(1 2 3 4 5)
PRIMARY_LABEL="NeMo-RL (weight_fifo) max_staleness_versions"
PINS=(policy.sampler=weight_fifo "policy.max_inflight_prompts=$((BATCH_SIZE * 6))" "policy.max_buffered_rollouts=$((BATCH_SIZE * 6))")
```

- [ ] **Step 6: Create the `ready_first` grid**

`examples/simulate/staleness_throughput/nemo_rl_ready_first/grid.sh`:

```bash
# NeMo-RL: the ready_first sampler, the ladder's bottom rung -- L1 only.
# Same L1 as nemo_rl/ and nemo_rl_weight_fifo/ (see those grids), but
# peek_batch is a plain FIFO over whatever finished: no version filter at
# sampling, no cancel at publish. max_staleness_versions therefore acts
# purely as an admission quota here, which is why this label carries no cap
# rule in staleness_sweep.py -- there is no ceiling for the figure to mark
# an exceedance against.
#
# This is the rung that shows what an L1-only bound does, inside a system
# whose other samplers add L3 and L2 on top of exactly this admission code.
PRESET=nemo_rl
PRIMARY_KNOB=policy.max_staleness_versions
PRIMARY_VALUES=(1 2 3 4 5)
PRIMARY_LABEL="NeMo-RL (ready_first) max_staleness_versions"
PINS=(policy.sampler=ready_first "policy.max_inflight_prompts=$((BATCH_SIZE * 6))" "policy.max_buffered_rollouts=$((BATCH_SIZE * 6))")
```

- [ ] **Step 7: Verify both grids run end to end**

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
source examples/simulate/staleness_throughput/blog_part2.env
WT="$(bash examples/simulate/staleness_throughput/pin_worktree.sh)" || exit 1
cd "${WT}"

bash examples/simulate/staleness_throughput/sweep.sh nemo_rl_weight_fifo 2>&1 | tail -15
bash examples/simulate/staleness_throughput/sweep.sh nemo_rl_ready_first 2>&1 | tail -15

# The figures were written inside the pinned checkout. Bring them back.
MAIN=/apdcephfs_zwfy/share_303760348/lhy/SimRL
for preset in nemo_rl_weight_fifo nemo_rl_ready_first; do
    cp examples/simulate/staleness_throughput/${preset}/figures/staleness_throughput.{png,svg} \
       "${MAIN}/examples/simulate/staleness_throughput/${preset}/figures/"
done
```

Expected: both print five `[run]` lines, then a per-point table with `span`, `tok/s`, `waste%` and a staleness spread, and write `figures/staleness_throughput.png` plus `.svg`. Neither may report `FAILED` or a consumption-gate error. Every point must consume `BATCH_SIZE * GROUP_SIZE * N_VERSIONS = 16*8*10 = 1280` trajectories.

- [ ] **Step 8: Record what the ladder showed**

Append the two presets' per-point tables to `/tmp/task5_ladder.txt`. Task 9 interprets them; this step only preserves the raw output so the interpretation is checkable.

- [ ] **Step 9: Commit**

```bash
git add examples/simulate/staleness_throughput/pin_worktree.sh \
        examples/simulate/staleness_throughput/nemo_rl_ready_first/grid.sh \
        examples/simulate/staleness_throughput/nemo_rl_weight_fifo/grid.sh \
        srl/visualizer/staleness_sweep.py tests/test_staleness_sweep_plot.py \
        examples/simulate/staleness_throughput/nemo_rl_ready_first/figures \
        examples/simulate/staleness_throughput/nemo_rl_weight_fifo/figures
git commit -m "feat(simulate): add the NeMo-RL sampler-ladder grids isolating L2 from L3"
```

---

### Task 6: Correct the stale orange-line claim

Two documents say the figure's line encodes effective training throughput. The code says it encodes achieved maximum staleness. Post 2's "how to read this figure" section is built on the correct reading, so the repo must not contradict it.

**Files:**
- Modify: `examples/simulate/staleness_throughput/README.md:12-18`
- Modify: `docs/superpowers/specs/2026-10-23-staleness-throughput-sweep-design.md`

- [ ] **Step 1: Confirm what the code does**

```bash
sed -n '164,172p' srl/visualizer/staleness_sweep.py
grep -n "twin.plot(xs, series" srl/visualizer/staleness_sweep.py
grep -rn "line across the blue" examples/simulate/staleness_throughput/README.md docs/superpowers/specs/
```

Expected: `staleness_series` returns `[bd.max_staleness for _, bd in points]`; `twin.plot` draws exactly that series; and `grep` finds the wrong claim in the README. Record whether the 2026-10-23 spec phrases it differently.

- [ ] **Step 2: Fix the README's "Reading the figure" opening**

In `examples/simulate/staleness_throughput/README.md`, replace the first paragraph of `## Reading the figure` (currently "A bar's height is ... effective training throughput.") with:

```markdown
A bar's height is the fleet's full generation throughput, in tokens per second.
Its blue segments are tokens that reached a training batch, keyed by the
staleness they carried; their total is the effective training throughput. Its
hatched segments are tokens that were generated and then thrown away, keyed by
why. The line on the right axis is the highest staleness any consumed
trajectory in that run actually reached -- not a throughput, and not the knob
setting, which is already on the x axis. A red cross on that line marks a point
whose achieved staleness exceeded the ceiling its own knob is designed to
impose.
```

Then delete the now-duplicated paragraph further down that begins "The number above each bar is the highest staleness", keeping only its second half about span:

```markdown
Span is not drawn on the figure; every bar in a figure finished the same number
of training steps on the same number of trajectories (the gate below enforces
this), so span differences are a secondary story told in `RESULTS.md`'s
per-point table, not the figure's own claim.
```

- [ ] **Step 3: Fix the same claim in the 2026-10-23 spec**

In `docs/superpowers/specs/2026-10-23-staleness-throughput-sweep-design.md`, in the `## The figure this exists to produce` section, replace the sentence "The boundary between the consumed segments and the waste segments is the *effective training throughput*, and the top of the stack is what the hardware actually produced." with:

```markdown
The boundary between the consumed segments and the waste segments is the
*effective training throughput*, and the top of the stack is what the hardware
actually produced. The figure's own line is on a separate right axis and
carries the run's achieved maximum staleness, not either of those rates.
```

- [ ] **Step 4: Verify no stale phrasing survives**

```bash
grep -rn "line across the blue\|line is the effective" \
  examples/simulate/staleness_throughput/ docs/superpowers/specs/ ; echo "exit=$?"
```

Expected: no matches, `exit=1`.

- [ ] **Step 5: Commit**

```bash
git add examples/simulate/staleness_throughput/README.md \
        docs/superpowers/specs/2026-10-23-staleness-throughput-sweep-design.md
git commit -m "docs(simulate): the sweep figure's line is achieved max staleness, not throughput"
```

---

### Task 7: E3 — run Part II's thirteen sweeps and regenerate RESULTS.md

**Files:**
- Modify: `examples/simulate/staleness_throughput/run_all.sh` (preset list)
- Modify: `examples/simulate/staleness_throughput/RESULTS.md` (rewritten)
- Output: `examples/simulate/staleness_throughput/*/figures/staleness_throughput.{png,svg}`

**Interfaces:**
- Consumes: Tasks 1, 2, 4, 5.
- Produces: one finished run tree per point under `outputs/simulate/staleness_throughput/<preset>/`, and a `points.tsv` manifest per preset. Tasks 11, 13 and 14 read these.

- [ ] **Step 1: Add the two ladder presets to the runner**

In `examples/simulate/staleness_throughput/run_all.sh`, insert into the `PRESETS=(...)` array after `nemo_rl_in_order`:

```bash
    nemo_rl_ready_first
    nemo_rl_weight_fifo
```

- [ ] **Step 2: Run every preset**

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
source examples/simulate/staleness_throughput/blog_part2.env
WT="$(bash examples/simulate/staleness_throughput/pin_worktree.sh)" || exit 1
cd "${WT}"

bash examples/simulate/staleness_throughput/run_all.sh 2>&1 | tee /tmp/task7_run_all.log | tail -30

# Figures were written inside the pinned checkout. Bring every preset's back.
MAIN=/apdcephfs_zwfy/share_303760348/lhy/SimRL
for d in examples/simulate/staleness_throughput/*/figures; do
    [[ -f "${d}/staleness_throughput.png" ]] || continue
    cp "${d}"/staleness_throughput.{png,svg} "${MAIN}/${d}/"
done
```

Expected: a `================ summary ================` block listing every preset as `ok`. At ~10s per point and `MAX_PARALLEL=16` this is minutes, not hours.

`prime_rl_lag` is the one preset expected to be able to fail here, because its loose `target_lag` end can livelock. If it reports `FAILED`, that is data, not a blocker: continue, and record which point livelocked from `outputs/simulate/staleness_throughput/prime_rl_lag/*/sweep.log` (look for `WARNING: Simulation livelocked!`).

- [ ] **Step 3: Collect the per-point tables**

```bash
for d in examples/simulate/staleness_throughput/*/; do
  p="$(basename "$d")"; [[ -f "$d/grid.sh" ]] || continue
  m="outputs/simulate/staleness_throughput/${p}/points.tsv"; [[ -f "$m" ]] || continue
  label="$(grep -oP '(?<=^PRIMARY_LABEL=").*(?="$)' "$d/grid.sh")"
  echo "===== ${p} ====="
  srl-staleness-plot "$m" --primary-label "$label" --out "$d/figures/staleness_throughput.png" 2>&1
done | tee /tmp/task7_tables.txt | tail -60
```

Expected: a table per preset. Any preset whose output raises the new version-count gate from Task 4 has a livelocked point; note it and exclude it from cross-framework claims rather than silencing the gate.

- [ ] **Step 4: Verify the regime actually opened admission where it should**

```bash
grep -c "S0 only\|S0:" /tmp/task7_tables.txt
awk '/^=====/{p=$2} /maxS|max staleness/{print p, $0}' /tmp/task7_tables.txt | head -40
```

A preset whose every point sits at staleness 0 with 0% waste ran fully synchronously — admission never opened, and nothing can be concluded about its threshold. `prime_rl` is *expected* to look like this (its `target_lag=1` default gates admission); any *other* preset that does needs its pins re-checked before Task 15 describes it.

- [ ] **Step 5: Rewrite RESULTS.md for the new regime**

Rewrite `examples/simulate/staleness_throughput/RESULTS.md` from `/tmp/task7_tables.txt`, keeping the existing document's section structure (`## Regime`, `## Sweep execution`, `## Per-point table`, `## Per-preset findings`, `## The cap marker, checked against this run`) and replacing every number. The regime block must read:

```
backend      cpp (SIMRL_BACKEND), pinned rather than auto so every point comes from one engine
trace        outputs/workload/qwen3_8b_dapo_38912_tp1/joint.jsonl
             1024 groups x 8, cap 38912, mean 10660 tok, median 8673, p95 25251,
             truncated_fraction 0.0045
model        Qwen3-8B
rollout      2 instances x TP1          (2 GPUs)
training     hydraulis TP2 / PP3 / DP1  (6 GPUs)
batch_size   16 groups      group_size 8      n_versions 10
rollout cost composed, kernel table outputs/profile/qwen3_8b/kernel_tp1/kernel
train cost   outputs/cost/qwen3_8b_tp2_pp3_thd/training_hydraulis.json
```

Carry forward, in the regime section, the cap-38912 extrapolation caveat from the design spec: a 38912-token unsplittable microbatch sits outside the training fit's domain on four features, worst case `sum_squared_tokens` at 8.27x its fitted bound. State that Task 11's cap-10240 arm is the answer to it, and that rollout and staleness numbers are the figures' claim.

Every per-preset finding must describe that preset's own knob against itself. Do not compare presets to each other in this file — Task 15's post does that, under Task 11's matched-staleness arm.

- [ ] **Step 6: Commit**

```bash
git add examples/simulate/staleness_throughput/
git commit -m "feat(simulate): re-run every staleness sweep at BATCH_SIZE=16, regenerate results"
```

---

### Task 8: E4 — per-training-batch staleness for the L1-only frameworks

Part III-1's evidence that a count-based L1 does not bound an individual trajectory's staleness. Needs a run long enough for the tail to bite, which `N_VERSIONS=10` is not.

**Files:**
- Create: `examples/simulate/staleness_post2/run_l1_violations.sh`
- Output: `outputs/simulate/staleness_post2/l1_violations/<preset>/`

**Interfaces:**
- Consumes: Tasks 1, 3.
- Produces: three finished long runs whose `request` streams Task 14 reduces with `consumed_by_step`.

- [ ] **Step 1: Write the driver**

`examples/simulate/staleness_post2/run_l1_violations.sh`:

```bash
#!/usr/bin/env bash
# Part III-1: does an L1-only bound hold per training batch, or only on average?
#
# Three frameworks whose only staleness control is an admission count, each at
# its tightest non-degenerate setting, run long enough for the trace's response
# tail to outlive several training versions. The figure these feed plots one
# stacked bar per training batch, so a batch that carries a trajectory above
# the knob's value is visible individually rather than averaged away.
#
# N_VERSIONS is deliberately far above the sweep's own 10: staleness cannot
# exceed the number of versions a run contains, so a short run reports its own
# length instead of the mechanism.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
RUNS="${RUNS:-${ROOT_DIR}/outputs/simulate/staleness_post2/l1_violations}"

export SIMRL_BACKEND="${SIMRL_BACKEND:-cpp}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export GROUP_SIZE="${GROUP_SIZE:-8}"
export N_VERSIONS="${N_VERSIONS:-50}"
export MAX_OUTPUT_LENGTH="${MAX_OUTPUT_LENGTH:-38912}"
export TRACE="${TRACE:-${ROOT_DIR}/outputs/workload/qwen3_8b_dapo_38912_tp1/joint.jsonl}"
export N_INSTANCES="${N_INSTANCES:-2}"
export ROLLOUT_TP="${ROLLOUT_TP:-1}"
export TRAINING_TP="${TRAINING_TP:-2}"
export TRAINING_PP="${TRAINING_PP:-3}"
export TRAINING_DP="${TRAINING_DP:-1}"

# preset:knob=value -- each framework's tightest setting that still admits ahead.
POINTS=(
    "areal:policy.max_head_offpolicyness=1"
    "skyrl:policy.max_staleness_steps=1"
    "nemo_rl_ready_first:policy.sampler=ready_first policy.max_staleness_versions=1"
)

for point in "${POINTS[@]}"; do
    name="${point%%:*}"
    overrides="${point#*:}"
    policy="${name%%_*}"
    [[ "${name}" == nemo_rl_ready_first ]] && policy=nemo_rl
    [[ "${name}" == "areal" || "${name}" == "skyrl" ]] && policy="${name}"
    run_dir="${RUNS}/${name}"
    mkdir -p "${run_dir}"
    echo "[run] ${name}  (${overrides})"
    (
        export OUTPUT_DIR="${run_dir}"
        export POLICY="${policy}"
        export EXTRA_OVERRIDES="${overrides} +log_exclude='instance,rollout_step'"
        bash "${ROOT_DIR}/examples/simulate/psrl_aligned.sh" > "${run_dir}/run.out" 2>&1
    )
    rm -rf "${run_dir}/logs/instance" "${run_dir}/logs/rollout_step.jsonl"
    grep -E "Simulation complete|livelock" "${run_dir}/run.out" || true
done
```

- [ ] **Step 2: Run it**

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
bash examples/simulate/staleness_post2/run_l1_violations.sh 2>&1 | tail -12
```

Expected: three `Simulation complete: 50 versions in ...s` lines, no livelock warning.

- [ ] **Step 3: Check the invariant the figure exists to test**

```bash
python - <<'PY'
from pathlib import Path
from srl.diagnosis.staleness import consumed_by_step
from srl.telemetry.store import JsonlStore

ROOT = Path("outputs/simulate/staleness_post2/l1_violations")
KNOB = 1
for name in ("areal", "skyrl", "nemo_rl_ready_first"):
    per_step = consumed_by_step(JsonlStore(ROOT / name / "logs"))
    heights = {sum(c.values()) for c in per_step.values()}
    over = {v: {s: n for s, n in c.items() if s > KNOB} for v, c in per_step.items()}
    over = {v: c for v, c in over.items() if c}
    worst = max((s for c in per_step.values() for s in c), default=0)
    print(f"{name}: steps={len(per_step)} heights={sorted(heights)} "
          f"max_staleness={worst} batches_over_knob={len(over)}/{len(per_step)}")
PY
```

Expected: every `heights` set is exactly `{128}` (`BATCH_SIZE * GROUP_SIZE`), confirming no batch was short. `batches_over_knob` is the finding: a nonzero count at `knob=1` is the post's claim that an L1-only bound does not hold per batch. Record the three numbers verbatim — Task 14 draws them and Task 15 quotes them.

If `batches_over_knob` is 0 for all three, the claim does not hold in this regime and Task 15 must say so instead of asserting the opposite. Do not adjust the knob to manufacture a violation.

- [ ] **Step 4: Commit**

```bash
git add examples/simulate/staleness_post2/run_l1_violations.sh
git commit -m "feat(simulate): add the Part III-1 L1-only per-batch violation runs"
```

---

### Task 9: E6 — interpret the L2/L3 ablation ladder

The runs already exist from Tasks 5 and 7. This task is the attribution: which rung buys what, and does the cross-framework check agree.

**Files:**
- Create: `examples/simulate/staleness_post2/README.md`
- Output: `/tmp/task9_ladder.txt`

**Interfaces:**
- Consumes: Tasks 5, 7.
- Produces: the ladder's marginal effects, as text, for Tasks 14 and 15.

- [ ] **Step 1: Reduce all five relevant presets to one table**

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
python - <<'PY' | tee /tmp/task9_ladder.txt
from pathlib import Path
from srl.diagnosis.staleness import staleness_breakdown
from srl.telemetry.store import JsonlStore

ROOT = Path("outputs/simulate/staleness_throughput")
LADDER = ["nemo_rl_ready_first", "nemo_rl_weight_fifo", "nemo_rl"]
CROSS = ["areal", "roll"]

def table(presets, knobs):
    print(f"{'preset':24} {'knob':>5} {'maxS':>5} {'effTP':>8} {'genTP':>8} "
          f"{'waste%':>7} {'span':>8} {'vers':>5}")
    for preset in presets:
        for knob in knobs:
            run = ROOT / preset / f"p{knob}"
            if not (run / "logs" / "request.jsonl").exists():
                continue
            bd = staleness_breakdown(JsonlStore(run / "logs"))
            eff = bd.total_consumed_tokens / bd.span
            waste = 100 * bd.total_wasted_tokens / max(1, bd.total_consumed_tokens + bd.total_wasted_tokens)
            print(f"{preset:24} {knob:>5} {bd.max_staleness:>5} {eff:>8.0f} "
                  f"{bd.throughput:>8.0f} {waste:>7.1f} {bd.span:>8.0f} {bd.n_versions:>5}")

print("== NeMo-RL ladder: L1 -> L1+L3 -> L1+L2+L3, identical L1 ==")
table(LADDER, [1, 2, 3, 4, 5])
print()
print("== cross-framework check: same L1 bucket, ROLL adds L2+L3 ==")
table(CROSS, [0, 1, 2, 3, 4, 5])
PY
```

Expected: a row per point. Every row's `vers` must read 10; a row that does not is livelocked and is excluded from the comparison.

- [ ] **Step 2: Compute the two marginal effects**

```bash
python - <<'PY'
from pathlib import Path
from srl.diagnosis.staleness import staleness_breakdown
from srl.telemetry.store import JsonlStore

ROOT = Path("outputs/simulate/staleness_throughput")

def eff(preset, knob):
    bd = staleness_breakdown(JsonlStore(ROOT / preset / f"p{knob}" / "logs"))
    return bd.total_consumed_tokens / bd.span, bd.max_staleness

print(f"{'knob':>4} {'L3 effect':>12} {'L2 effect':>12}  (ratio of effective throughput)")
for knob in (1, 2, 3, 4, 5):
    rf, rf_s = eff("nemo_rl_ready_first", knob)
    wf, wf_s = eff("nemo_rl_weight_fifo", knob)
    wd, wd_s = eff("nemo_rl", knob)
    print(f"{knob:>4} {wf/rf:>12.3f} {wd/wf:>12.3f}   maxS {rf_s}/{wf_s}/{wd_s}")
PY
```

Expected: `L3 effect = weight_fifo / ready_first` and `L2 effect = windowed / weight_fifo`. Record both columns and the achieved staleness triple at each knob. The staleness triple is the other half of the story: adding L3 should pull achieved staleness down to the knob, and `ready_first`'s should overshoot it.

- [ ] **Step 3: Write up what the ladder found**

Create `examples/simulate/staleness_post2/README.md`:

```markdown
# Blog post 2 experiment drivers

Runs that the per-knob sweep under `../staleness_throughput/` does not cover.

    bash run_l1_violations.sh       # Part III-1: per-batch staleness of L1-only bounds
    bash run_matched_staleness.sh   # Part III-4: every framework at equal achieved staleness

Design: `/apdcephfs_zwfy/share_303760348/lhy/SimRL/docs/superpowers/specs/2026-10-31-staleness-blog-two-experiments-design.md`

## Why the L2/L3 ablation runs inside NeMo-RL

Two cross-framework pairings that look like single-layer ablations are not.

AReaL's L1 is `(ofp + V + 1) * B - (accepted + running)` with an `accepted`
counter that never decrements: a cumulative bucket coupled to training
progress. TRL's is `max(k, 1) * B - buffered` with `buffered` released the
instant generation finishes: a flat concurrency cap. Different mechanism
classes, so an AReaL-vs-TRL difference cannot be attributed to TRL's L3.

ROLL's L1 is algebraically AReaL's, not TRL's -- `RollPolicy`'s own docstring
says so -- so ROLL-vs-TRL is not an L2 ablation either.

`NeMoRLPolicy._gate_window()` returns `max_staleness_versions` for every
sampler except `in_order`, so `ready_first`, `weight_fifo` and `windowed`
share one admission implementation byte for byte and differ only in what they
add on top:

| sampler | L1 | L2 | L3 |
|---|---|---|---|
| `ready_first` | yes | no | no |
| `weight_fifo` | yes | no | version filter at sampling |
| `windowed` | yes | cancel at publish | version filter at sampling |

`weight_fifo - ready_first` is L3's marginal effect and
`windowed - weight_fifo` is L2's. AReaL-to-ROLL then checks the conclusion
outside one codebase, on the same L1 bucket; note that ROLL fuses L2 and L3
at the same event, which is why the ladder is needed to separate them.
```

Record the measured marginal effects in the commit message, not in this file.

- [ ] **Step 4: Commit**

```bash
git add examples/simulate/staleness_post2/README.md
git commit -m "docs(simulate): record the NeMo-RL ladder's L2/L3 marginal effects"
```

---

### Task 10: E5 — attribute the L1 admission findings

Two claims Part III-2 makes, each of which must come from telemetry rather than assertion.

**Files:**
- Output: `/tmp/task10_admission.txt`

**Interfaces:**
- Consumes: Task 7's runs.
- Produces: the attribution numbers Task 15 quotes.

- [ ] **Step 1: Test whether loosening admission costs throughput, and why**

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
python - <<'PY' | tee /tmp/task10_admission.txt
import json
from pathlib import Path
from srl.diagnosis.staleness import staleness_breakdown
from srl.telemetry.store import JsonlStore

ROOT = Path("outputs/simulate/staleness_throughput")

def detail(preset, knob):
    run = ROOT / preset / f"p{knob}"
    bd = staleness_breakdown(JsonlStore(run / "logs"))
    preempt = aborts = reroutes = reprefill = consumed = 0
    with (run / "logs" / "request.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("event") != "consume":
                continue
            consumed += 1
            preempt += r.get("num_preemptions") or 0
            aborts += r.get("num_aborts") or 0
            reroutes += r.get("num_reroutes") or 0
            reprefill += r.get("reprefill_tokens") or 0
    return dict(
        knob=knob, maxS=bd.max_staleness, span=bd.span, vers=bd.n_versions,
        eff=bd.total_consumed_tokens / bd.span,
        preempt_per_traj=preempt / max(1, consumed),
        aborts_per_traj=aborts / max(1, consumed),
        reprefill_per_traj=reprefill / max(1, consumed),
        reprefill_share=reprefill / max(1, bd.total_consumed_tokens),
    )

for preset, knobs in (("areal", range(6)), ("skyrl", range(6)), ("trl", range(6))):
    print(f"== {preset} ==")
    print(f"{'knob':>4} {'maxS':>4} {'eff':>7} {'span':>7} {'vers':>4} "
          f"{'preempt/tj':>11} {'abort/tj':>9} {'reprefill/tj':>13} {'rp share':>9}")
    for knob in knobs:
        if not (ROOT / preset / f"p{knob}" / "logs" / "request.jsonl").exists():
            continue
        d = detail(preset, knob)
        print(f"{d['knob']:>4} {d['maxS']:>4} {d['eff']:>7.0f} {d['span']:>7.0f} "
              f"{d['vers']:>4} {d['preempt_per_traj']:>11.2f} {d['aborts_per_traj']:>9.2f} "
              f"{d['reprefill_per_traj']:>13.0f} {d['reprefill_share']:>9.3f}")
    print()
PY
```

Expected: a table per preset. The question is whether `eff` is non-monotonic in the knob, and if so whether `preempt/tj` and `reprefill share` rise across the same range. Record the answer either way — a monotonic `eff` means the batch-8 non-monotonicity did not survive the regime change, and Task 15 must drop the claim rather than restate it.

- [ ] **Step 2: Ask the analysis subagent to attribute the span**

Dispatch the `analysis` subagent with this request:

> Two runs in `/apdcephfs_zwfy/share_303760348/lhy/SimRL`:
> `outputs/simulate/staleness_throughput/areal/p2` and `.../areal/p5`.
> Both finished 10 training versions on the same trace and mesh; `p5` admits
> more work. Replay both and attribute the difference in their spans. I want
> to know which component the extra span sits in (rollout-bound idle,
> training-bound idle, re-prefill after preemption, KV-pool contention), and
> whether the extra admitted work is paying for itself. Diagnose only; do not
> claim a speedup.

Record its conclusion verbatim in `/tmp/task10_admission.txt`.

- [ ] **Step 3: Compare the two coupling styles at equal achieved staleness**

verl `drop` separates admission (`num_warmup_batches`) from the bound
(`max_off_policy_threshold`); TRL has one knob that drives both. Compare them
where their *achieved* staleness matches, not where their knobs match.

```bash
python - <<'PY' | tee -a /tmp/task10_admission.txt
from pathlib import Path
from srl.diagnosis.staleness import staleness_breakdown
from srl.telemetry.store import JsonlStore

ROOT = Path("outputs/simulate/staleness_throughput")

def points(preset, pattern):
    out = {}
    for run in sorted((ROOT / preset).glob(pattern)):
        if not (run / "logs" / "request.jsonl").exists():
            continue
        bd = staleness_breakdown(JsonlStore(run / "logs"))
        if bd.n_versions != 10:
            print(f"  skip {preset}/{run.name}: finished {bd.n_versions} versions")
            continue
        eff = bd.total_consumed_tokens / bd.span
        waste = 100 * bd.total_wasted_tokens / max(1, bd.total_consumed_tokens + bd.total_wasted_tokens)
        out.setdefault(bd.max_staleness, []).append((run.name, eff, waste, bd.span))
    return out

print("== verl (drop), all warmup x threshold points, keyed by achieved staleness ==")
verl = points("verl_v1", "s*_p*")
print("== TRL, keyed by achieved staleness ==")
trl = points("trl", "p*")

for bound in sorted(set(verl) & set(trl)):
    print(f"\n-- achieved max staleness {bound} --")
    best_v = max(verl[bound], key=lambda r: r[1])
    best_t = max(trl[bound], key=lambda r: r[1])
    for tag, (name, eff, waste, span) in (("verl", best_v), ("TRL", best_t)):
        print(f"  {tag:5} best={name:10} eff={eff:7.0f} waste={waste:5.1f}% span={span:7.0f}")
    print(f"  verl/TRL = {best_v[1]/best_t[1]:.3f}x")
PY
```

Expected: for each achieved bound reached by both, the best point of each and their ratio. The claim to test is whether verl's separable admission converts into higher effective throughput. Post 3 already recorded a counter-example where TRL beat verl `drop` despite discarding more, so a result in either direction is reportable — record what it is.

- [ ] **Step 4: Commit the attribution record**

No source changed in this task. Append the three findings to the Task 9 README under a new section so they are version-controlled rather than living in `/tmp`:

```bash
cat >> examples/simulate/staleness_post2/README.md <<'EOF'

## What the admission arm measured

Part III-2 asks two things of the sweep that already ran: whether loosening an
L1-only quota can cost throughput, and whether separating admission from the
bound (verl `drop`) beats coupling them (TRL) at equal achieved staleness.
Both are answered from `outputs/simulate/staleness_throughput/` without new
runs -- the per-trajectory preemption, abort and re-prefill counters in each
run's `request` stream carry the attribution, and the verl grid's two axes
already span the admission-versus-bound trade-off.
EOF
git add examples/simulate/staleness_post2/README.md
git commit -m "docs(simulate): record how the Part III-2 admission arm is measured"
```

---

### Task 11: E7 and E8 — every framework at equal achieved staleness, twice

Part III-4's figure, plus the cap-10240 robustness arm that answers the training-fit extrapolation.

**Files:**
- Create: `examples/simulate/staleness_post2/run_matched_staleness.sh`
- Output: `outputs/simulate/staleness_post2/matched_38912/`, `outputs/simulate/staleness_post2/matched_10240/`

**Interfaces:**
- Consumes: Tasks 1, 2, 4.
- Produces: per framework and target bound, a run directory whose achieved max staleness equals the target, plus `matched.tsv` recording `framework<TAB>bound<TAB>knob<TAB>run_dir`. Task 14 reads these.

- [ ] **Step 1: Write the driver**

A framework's knob and its achieved staleness do not agree 1:1 — verl's span formula is `v_train - admit_version + 1`, NeMo-RL `in_order` stamps a target step so it lands one under its knob, and several frameworks overshoot. Rather than hardcode per-framework offsets, the driver searches: it runs each candidate knob, reads the achieved staleness back, and keeps the point that matches the target.

`examples/simulate/staleness_post2/run_matched_staleness.sh`:

```bash
#!/usr/bin/env bash
# Part III-4: every framework's effective throughput at equal achieved staleness.
#
# A framework's knob is not its achieved staleness. verl's own span formula is
# v_train - admit_version + 1, NeMo-RL's in_order stamps a target step and lands
# one under its knob, and an L1-only quota can overshoot its knob entirely. So
# this sweeps each framework's knob, reads the achieved maximum staleness back
# out of the finished run, and keeps the point that hit the target -- rather
# than trusting a per-framework offset table to stay correct.
#
# A framework that cannot reach a target bound on this trace has no bar at it.
# That is a property of the mechanism, not a gap in the data.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
TAG="${TAG:-38912}"
RUNS="${RUNS:-${ROOT_DIR}/outputs/simulate/staleness_post2/matched_${TAG}}"
BOUNDS=(${BOUNDS:-1 2 3})
CANDIDATES=(${CANDIDATES:-1 2 3 4 5 6})

export SIMRL_BACKEND="${SIMRL_BACKEND:-cpp}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export GROUP_SIZE="${GROUP_SIZE:-8}"
export N_VERSIONS="${N_VERSIONS:-10}"
export MAX_OUTPUT_LENGTH="${MAX_OUTPUT_LENGTH:-38912}"
export TRACE="${TRACE:-${ROOT_DIR}/outputs/workload/qwen3_8b_dapo_38912_tp1/joint.jsonl}"
export N_INSTANCES="${N_INSTANCES:-2}"
export ROLLOUT_TP="${ROLLOUT_TP:-1}"
export TRAINING_TP="${TRAINING_TP:-2}"
export TRAINING_PP="${TRAINING_PP:-3}"
export TRAINING_DP="${TRAINING_DP:-1}"

POOL_PIN="policy.max_inflight_prompts=$((BATCH_SIZE * 6)) policy.max_buffered_rollouts=$((BATCH_SIZE * 6))"

# label|policy|knob|extra pins
FRAMEWORKS=(
    "verl (drop)|verl_v1|policy.max_off_policy_threshold|policy.num_warmup_batches=1 policy.max_off_policy_strategy=drop"
    "TRL|trl|policy.max_staleness|"
    "AReaL|areal|policy.max_head_offpolicyness|"
    "SkyRL|skyrl|policy.max_staleness_steps|"
    "OpenRLHF|openrlhf|policy.async_queue_size|policy.partial_rollout_enable=true"
    "slime|slime|policy.group_prefetch_factor|policy.server_concurrency=$((BATCH_SIZE * GROUP_SIZE / N_INSTANCES))"
    "ROLL|roll|policy.async_generation_ratio|"
    "prime-rl|prime_rl|policy.target_lag|policy.max_off_policy_steps=3"
    "Dressage|dressage|policy.keep_versions|"
    "NeMo-RL (windowed)|nemo_rl|policy.max_staleness_versions|policy.sampler=windowed ${POOL_PIN}"
    "NeMo-RL (in_order)|nemo_rl|policy.max_lookahead_versions|policy.sampler=in_order ${POOL_PIN}"
)

mkdir -p "${RUNS}"
MANIFEST="${RUNS}/matched.tsv"
: > "${MANIFEST}"

for entry in "${FRAMEWORKS[@]}"; do
    IFS='|' read -r label policy knob pins <<< "${entry}"
    for candidate in "${CANDIDATES[@]}"; do
        run_dir="${RUNS}/${policy}_$(echo "${label}" | tr -cd '[:alnum:]')/k${candidate}"
        if [[ ! -f "${run_dir}/logs/request.jsonl" ]]; then
            mkdir -p "${run_dir}"
            (
                export OUTPUT_DIR="${run_dir}"
                export POLICY="${policy}"
                export EXTRA_OVERRIDES="${knob}=${candidate} ${pins} +log_exclude='instance,rollout_step'"
                bash "${ROOT_DIR}/examples/simulate/psrl_aligned.sh" > "${run_dir}/run.out" 2>&1
            ) || { echo "  [fail] ${label} ${knob}=${candidate}"; continue; }
            rm -rf "${run_dir}/logs/instance" "${run_dir}/logs/rollout_step.jsonl"
        fi
        read -r achieved versions < <(python - "${run_dir}" <<'PY'
import sys
from pathlib import Path
from srl.diagnosis.staleness import staleness_breakdown
from srl.telemetry.store import JsonlStore
try:
    bd = staleness_breakdown(JsonlStore(Path(sys.argv[1]) / "logs"))
    print(bd.max_staleness, bd.n_versions)
except Exception:
    print(-1, -1)
PY
)
        printf '%s\t%s\t%s\t%s\t%s\n' "${label}" "${achieved}" "${candidate}" "${versions}" "${run_dir}" >> "${MANIFEST}"
        echo "  ${label}  ${knob}=${candidate}  ->  achieved=${achieved} versions=${versions}"
    done
done

echo ""
echo "== matched points per target bound =="
for bound in "${BOUNDS[@]}"; do
    echo "-- bound ${bound} --"
    awk -F'\t' -v b="${bound}" -v v="${N_VERSIONS}" \
        '$2==b && $4==v {printf "  %-22s knob=%-3s %s\n", $1, $3, $5}' "${MANIFEST}"
done
```

- [ ] **Step 2: Run the cap-38912 arm**

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
bash examples/simulate/staleness_post2/run_matched_staleness.sh 2>&1 | tee /tmp/task11_38912.log | tail -45
```

Expected: a line per candidate showing its achieved staleness, then a matched-points block per target bound. A framework listed under a bound with `versions` equal to 10 is usable; any other row is excluded by the driver's own `awk` filter.

Record which frameworks reached which bounds. A framework absent from a bound is reported as absent in the post, not quietly dropped.

- [ ] **Step 3: Run the cap-10240 robustness arm**

```bash
TAG=10240 \
MAX_OUTPUT_LENGTH=10240 \
TRACE=/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/workload/qwen3_8b_dapo_tp1/joint.jsonl \
bash examples/simulate/staleness_post2/run_matched_staleness.sh 2>&1 | tee /tmp/task11_10240.log | tail -45
```

Expected: the same shape of output under `outputs/simulate/staleness_post2/matched_10240/`. If that trace path does not exist, build it first with `srl-workload` at `max_output_tokens=10240` against the same dataset and model, and record the command used.

- [ ] **Step 4: Check the ordering agrees between the two caps**

```bash
python - <<'PY' | tee /tmp/task11_ordering.txt
from pathlib import Path
from srl.diagnosis.staleness import check_same_consumption, staleness_breakdown
from srl.telemetry.store import JsonlStore

ROOT = Path("outputs/simulate/staleness_post2")

def ranking(tag, bound, n_versions=10):
    best = {}
    for line in (ROOT / f"matched_{tag}" / "matched.tsv").read_text().splitlines():
        label, achieved, knob, versions, run = line.split("\t")
        if int(achieved) != bound or int(versions) != n_versions:
            continue
        bd = staleness_breakdown(JsonlStore(Path(run) / "logs"))
        eff = bd.total_consumed_tokens / bd.span
        if label not in best or eff > best[label][0]:
            best[label] = (eff, bd)
    if len(best) > 1:
        check_same_consumption([(k, v[1]) for k, v in best.items()])
    return [k for k, _ in sorted(best.items(), key=lambda kv: -kv[1][0])], best

for bound in (1, 2, 3):
    try:
        order_a, best_a = ranking("38912", bound)
        order_b, best_b = ranking("10240", bound)
    except ValueError as exc:
        print(f"bound {bound}: gate refused -- {exc}")
        continue
    shared = [f for f in order_a if f in order_b]
    rel_a = [f for f in order_a if f in shared]
    rel_b = [f for f in order_b if f in shared]
    print(f"\nbound {bound}: {len(shared)} frameworks in both caps")
    print(f"  cap 38912 order: {rel_a}")
    print(f"  cap 10240 order: {rel_b}")
    print(f"  ORDERING {'AGREES' if rel_a == rel_b else 'DIFFERS'}")
    for f in shared:
        print(f"    {f:22} 38912={best_a[f][0]:7.0f}  10240={best_b[f][0]:7.0f}")
PY
```

Expected: per bound, the two orderings and whether they agree.

If they agree, the post reports the cap-38912 figure as its claim and cites this check. If they differ, the post reports the **cap-10240** ordering as the claim — that regime is inside the training fit's domain — and shows the cap-38912 figure as the post-3-comparable one, naming the disagreement. Do not pick whichever ordering reads better.

- [ ] **Step 5: Commit**

```bash
git add examples/simulate/staleness_post2/run_matched_staleness.sh
git commit -m "feat(simulate): add the matched-achieved-staleness driver and its cap-10240 arm"
```

---

### Task 12: Figure script skeleton and Part I figures

**Files:**
- Create: `/apdcephfs_zwfy/share_303760348/lhy/ft_local/blog/scripts/draw_simrl_experiments.py`
- Output: `assets/simrl-staleness/workload_lengths-blog.{png,svg,editable.svg}`, `assets/simrl-staleness/verl_alignment-blog.{png,svg,editable.svg}`

**Interfaces:**
- Consumes: Task 7's runs (for nothing yet), the regime trace, and the existing `verl_aligned_drop_real` run.
- Produces: module-level helpers reused by Tasks 13 and 14 — `configure()`, `canvas(name, w, h, number, title, subtitle)`, `fig_for(c)`, `axes_at(fig, c, x, y, w, h)`, `embed_plot(c, fig)`, `centered(c, x, y, s, size, color, bold)`, `foot(c, lines)`, `breakdown(run_dir) -> StalenessBreakdown`, and the colour constants `STALENESS_COLORS` / `SYSTEM_COLORS`.

- [ ] **Step 1: Verify the style layer imports in this environment**

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/ft_local/blog
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
python -c "
import sys; from pathlib import Path
ROOT=Path('.').resolve(); sys.path.insert(0,str(ROOT/'scripts')); sys.path.append(str(ROOT/'tmp/psrl-experiment-deps'))
import matplotlib; matplotlib.use('Agg')
from protocol_math import MathCanvas
from draw_blog_assets import STYLE, FONT_LATIN, BOLD_LATIN, FONT_CJK, INK, MUTED, TEAL, GOLD, RED, BLUE, LINE, PALE_TEAL
print('imports OK, fonts exist:', all(Path(p).exists() for p in (FONT_LATIN,BOLD_LATIN,FONT_CJK)))
"
```

Expected: `imports OK, fonts exist: True`.

- [ ] **Step 2: Write the skeleton with the shared helpers**

`scripts/draw_simrl_experiments.py`:

```python
"""Draw blog post 2's figures from SimRL's finished run directories.

Reads each run's telemetry through `srl.diagnosis.staleness`, so every number
on a figure traces to a `request.jsonl` row rather than to a recovered SVG
coordinate. Shares post 3's style layer (`draw_blog_assets`, `protocol_math`)
so the two posts look like one series.

Usage:
    python scripts/draw_simrl_experiments.py [--only NAME ...]
"""
from __future__ import annotations

import argparse
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIMRL = Path('/apdcephfs_zwfy/share_303760348/lhy/SimRL')
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.append(str(ROOT / 'tmp/psrl-experiment-deps'))
sys.path.append(str(SIMRL))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

from protocol_math import MathCanvas
from draw_blog_assets import (STYLE, FONT_LATIN, BOLD_LATIN, FONT_CJK,
                              INK, MUTED, TEAL, GOLD, RED, BLUE, LINE, PALE_TEAL)

from srl.diagnosis.staleness import consumed_by_step, staleness_breakdown
from srl.telemetry.store import JsonlStore

OUT = ROOT / 'assets/simrl-staleness'
SWEEPS = SIMRL / 'outputs/simulate/staleness_throughput'
PART2 = SIMRL / 'outputs/simulate/staleness_post2'

# Post 3's two scales, so a staleness level and a system keep one colour
# across both posts.
STALENESS_COLORS = ['#DAEAE4', '#ABCDBF', '#78B099', '#4B927B', '#286C5C', '#14453A']
SYSTEM_COLORS = [TEAL, GOLD, BLUE, '#8B7895', RED, '#5A8CA8', '#C98A3C',
                 '#6E7F8D', '#A4604F', '#3F6E5A', '#8A6FA8']
WASTE_FILL = '#d9d7cf'
WASTE_EDGE = '#6f6d66'


def configure():
    for p in [FONT_LATIN, BOLD_LATIN, FONT_CJK]:
        font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({'font.family': [STYLE['fonts']['latin']['family'],
                                         STYLE['fonts']['cjk']['family']],
                         'font.size': 20.16, 'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': MUTED, 'ytick.color': MUTED,
                         'axes.edgecolor': LINE, 'axes.linewidth': 1.0,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'path', 'svg.hashsalt': 'simrl-part2',
                         'hatch.linewidth': .6, 'savefig.transparent': True})


def canvas(name, w, h, number, title, subtitle):
    c = MathCanvas(name + '-blog', w, h, title, output_dir=OUT, pixel_scale=2)
    c.text(46, 28, number, 27, TEAL, True, maxw=w - 92)
    c.text(46, 76, title, 46, INK, True, maxw=w - 92)
    c.text(46, 145, subtitle, 29, MUTED, maxw=w - 92)
    return c


def fig_for(c):
    return plt.figure(figsize=(c.logical_w / 100, c.logical_h / 100), dpi=100)


def axes_at(fig, c, x, y, w, h):
    ax = fig.add_axes([x / c.logical_w, (c.logical_h - y - h) / c.logical_h,
                       w / c.logical_w, h / c.logical_h])
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=LINE, linewidth=.7, alpha=.65)
    ax.tick_params(length=0, pad=7, labelsize=20.16)
    ax.set_facecolor('none')
    return ax


def embed_plot(c, fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, transparent=True)
    buf.seek(0)
    raster = Image.open(buf).convert('RGBA')
    assert raster.size == c.im.size, f'Got {raster.size!r} against {c.im.size!r}.'
    c.im.paste(raster, (0, 0), raster)
    svg = io.StringIO()
    fig.savefig(svg, format='svg', transparent=True, metadata={'Date': None})
    value = svg.getvalue()
    value = value[value.index('<svg'):]
    value = re.sub(r'width="[^"]+"', f'width="{c.w}"', value, count=1)
    value = re.sub(r'height="[^"]+"', f'height="{c.h}"', value, count=1)
    c.svg.append(value)
    plt.close(fig)


def centered(c, x, y, s, size=28, color=INK, bold=False):
    w, _ = c.measure(s, size, bold)
    c.text(x - w / 2, y, s, size, color, bold)


def foot(c, lines):
    y = c.logical_h - 36 - 40 * len(lines)
    c.line(46, y - 17, c.logical_w - 46, y - 17)
    for i, text in enumerate(lines):
        c.text(46, y + i * 40, text, 26, MUTED, maxw=c.logical_w - 92)


def breakdown(run_dir):
    """One run's staleness composition, straight from its telemetry."""
    return staleness_breakdown(JsonlStore(Path(run_dir) / "logs"))


def effective(bd):
    """Tokens that reached a training batch, per second."""
    return bd.total_consumed_tokens / bd.span


FIGURES = {}


def figure(name):
    def register(fn):
        FIGURES[name] = fn
        return fn
    return register


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', nargs='*', default=None,
                        help='figure names to draw; default is all')
    args = parser.parse_args()
    configure()
    OUT.mkdir(parents=True, exist_ok=True)
    names = args.only or list(FIGURES)
    for name in names:
        c = FIGURES[name]()
        print(name, c.w, c.h, flush=True)


if __name__ == '__main__':
    main()
```

- [ ] **Step 3: Verify the skeleton runs with no figures registered**

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/ft_local/blog
python scripts/draw_simrl_experiments.py 2>&1 | tail -5
```

Expected: exits 0 and prints nothing (no figures registered yet).

- [ ] **Step 4: Add the workload length figure**

Append to `scripts/draw_simrl_experiments.py`, above `def main()`:

```python
TRACE = SIMRL / 'outputs/workload/qwen3_8b_dapo_38912_tp1/joint.jsonl'


def trace_lengths(path):
    """Per-response prompt and output token counts, from the trace itself."""
    import json
    prompts, outputs = [], []
    with Path(path).open() as f:
        for line in f:
            row = json.loads(line)
            if row.get('_meta'):
                continue
            for key, sink in (('prompt_len', prompts), ('output_len', outputs)):
                if key in row:
                    sink.append(row[key])
    return prompts, outputs


@figure('workload_lengths')
def workload_lengths():
    import numpy as np
    prompts, outputs = trace_lengths(TRACE)
    c = canvas('workload_lengths', 1280, 900, '实验 01 / 负载分布',
               '原始负载：prompt 很短，response 长尾很重',
               'Qwen3-8B · dapo-math-17k · 1024 个 prompt group，8192 条 response')
    fig = fig_for(c)

    for idx, (data, color, title, unit) in enumerate((
            (prompts, PALE_TEAL, 'prompt 长度', 'token'),
            (outputs, TEAL, 'response 长度', 'token'))):
        ax = axes_at(fig, c, 110 + idx * 580, 240, 480, 430)
        ax.hist(data, bins=40, color=color, edgecolor='none')
        mean, p95 = float(np.mean(data)), float(np.percentile(data, 95))
        for value, style, label in ((mean, '--', '均值'), (p95, ':', 'p95')):
            ax.axvline(value, color=RED, linestyle=style, linewidth=1.6)
            ax.text(value, ax.get_ylim()[1] * .96, f' {label} {value:.0f}',
                    color=RED, fontsize=19, va='top')
        ax.set_xlabel(f'{title} ({unit})', fontsize=22)
        ax.set_ylabel('条数', fontsize=22)
    embed_plot(c, fig)
    foot(c, ['prompt 上限 1024 token，response 上限 38912 token',
             'response 的长尾是 staleness 的来源：生成越久，生成版本与训练版本差距越大'])
    return c
```

- [ ] **Step 5: Draw it and check the numbers against the trace metadata**

```bash
python scripts/draw_simrl_experiments.py --only workload_lengths 2>&1 | tail -5
python -c "
import json
meta=json.loads(open('/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/workload/qwen3_8b_dapo_38912_tp1/joint.jsonl').readline())
s=meta['stats']
print('prompt mean/median/p95:', s['prompt']['mean'], s['prompt']['median'], s['prompt']['p95'])
print('output mean/median/p95:', s['output']['mean'], s['output']['median'], s['output']['p95'])
"
ls -la assets/simrl-staleness/
```

Expected: `workload_lengths 2560 1800`, the triple of files on disk, and the figure's drawn mean/p95 matching the trace metadata's `mean` and `p95` (prompt 149.7 / 245.85, output 10659.9 / 25251.5). If `trace_lengths` returns empty lists, the per-row key names differ from `prompt_len`/`output_len` — inspect one non-meta row and correct the keys.

- [ ] **Step 6: Add the verl alignment figure**

This figure is a two-panel reproduction of the real-versus-simulated instance load, with the agreement table as its footer. First re-measure the agreement so the footer is current:

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
grep -n "VERL_LOG_DIR\|OUTPUT_DIR" examples/simulate/verl_aligned.sh | head
srl-compare --help 2>&1 | head -20
```

Then run `srl-compare` between the simulated `verl_aligned` run and the real converted logs the script names, and record its span / running-request / KV-utilisation columns. Put those numbers in the figure's footer and in the post; do not reuse the values written in `verl_aligned.sh`'s header comment, which predate this plan.

Append to the figure script:

```python
VERL_REAL = SIMRL / 'outputs/simulate/verl_aligned_drop_real'
VERL_SIM = SIMRL / 'outputs/simulate/verl_aligned'
# Both runs carry an `instance` stream per rollout instance, and only these
# keys are common to the real and the simulated side: t, instance_id,
# num_running_reqs, num_waiting_reqs, kv_cache_usage. The real run has no
# `gateway` or `request` stream at all -- its telemetry was converted from
# verl's own sink -- so the instance stream is the only shared basis for this
# comparison, and it is what the original figures plotted.
VERL_INSTANCES = (0, 1)


def instance_series(root, instance_id):
    """`(t, running, kv_util)` for one rollout instance."""
    ts, running, kv = [], [], []
    for row in JsonlStore(Path(root) / 'logs').iter(f'instance/{instance_id}'):
        ts.append(row['t'])
        running.append(row.get('num_running_reqs') or 0)
        kv.append(row.get('kv_cache_usage') or 0.0)
    return ts, running, kv


@figure('verl_alignment')
def verl_alignment():
    """Real verl separate_async against SimRL, same run, same 5 steps."""
    c = canvas('verl_alignment', 1280, 1060, '实验 00 / 模拟器对齐',
               '真实 verl 运行与 SimRL 模拟的 instance 负载',
               'Qwen3-8B · H20 · 训练 TP2/PP3/DP1 · rollout 2×TP1 · batch 32 组 · 5 个训练步')
    fig = fig_for(c)
    for row_idx, (root, title, color) in enumerate((
            (VERL_REAL, '真实 verl', BLUE),
            (VERL_SIM, 'SimRL 模拟', TEAL))):
        ax = axes_at(fig, c, 120, 250 + row_idx * 370, 1040, 320)
        for inst in VERL_INSTANCES:
            ts, running, _ = instance_series(root, inst)
            ax.plot(ts, running, color=color, linewidth=1.2,
                    alpha=1.0 if inst == 0 else .55,
                    label=f'instance {inst}')
        ax.set_ylabel('在途请求数', fontsize=21)
        ax.set_title(title, fontsize=24, loc='left', color=INK)
        ax.legend(fontsize=17, frameon=False, loc='upper right')
        if row_idx == 1:
            ax.set_xlabel('wall-clock 时间 (s)', fontsize=22)
    embed_plot(c, fig)
    foot(c, ['此图使用真实 verl run 自身的配置：batch 32 组、response 上限 10240，与后文实验的 regime 不同',
             '两侧均取自各自的 instance 流；真实 run 没有 gateway/request 流，因此只比较二者共有的在途请求数'])
    return c
```

- [ ] **Step 7: Draw it**

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/ft_local/blog
python scripts/draw_simrl_experiments.py --only verl_alignment 2>&1 | tail -5
```

Expected: `verl_alignment 2560 1960` and three files on disk. If either run directory has no `gateway` stream, fall back to the `request` stream's `admit`/`complete` events to reconstruct concurrency, and record which source was used in the figure's footer.

- [ ] **Step 8: Commit**

The blog tree is not under version control, so there is nothing to commit here. Confirm the files landed instead:

```bash
ls -la /apdcephfs_zwfy/share_303760348/lhy/ft_local/blog/assets/simrl-staleness/
```

---

### Task 13: Part II's thirteen restyled sweep figures

**Files:**
- Modify: `/apdcephfs_zwfy/share_303760348/lhy/ft_local/blog/scripts/draw_simrl_experiments.py`
- Output: `assets/simrl-staleness/sweep_<preset>-blog.{png,svg,editable.svg}` x 13

**Interfaces:**
- Consumes: Task 12's helpers, Task 7's runs and `points.tsv` manifests.
- Produces: one figure per Part II section.

- [ ] **Step 1: Add the generic sweep-figure renderer**

The encoding must match `srl/visualizer/staleness_sweep.py` exactly, because Part II's "how to read this figure" paragraph explains that encoding. Append to the figure script:

```python
SWEEP_SECTIONS = [
    # (figure name, preset dir, Chinese section label, title, knob caption)
    ('verl_drop', 'verl_v1', '实验 02 / verl', 'verl（drop）：准入与上限是两个旋钮',
     'num_warmup_batches × max_off_policy_threshold'),
    ('verl_wait', 'verl_v1_wait', '实验 03 / verl', 'verl（wait）：等待不等于守住上限',
     'num_warmup_batches × max_off_policy_threshold'),
    ('trl', 'trl', '实验 04 / TRL', 'TRL：一个旋钮同时决定准入与丢弃', 'max_staleness'),
    ('areal', 'areal', '实验 05 / AReaL', 'AReaL：只靠 L1 额度桶', 'max_head_offpolicyness'),
    ('skyrl', 'skyrl', '实验 06 / SkyRL', 'SkyRL：只记录违规，不丢弃', 'max_staleness_steps'),
    ('openrlhf', 'openrlhf', '实验 07 / OpenRLHF', 'OpenRLHF：以 batch 为粒度的生成许可',
     'async_queue_size'),
    ('slime', 'slime_l1', '实验 08 / slime', 'slime：两个计数各自受限的准入阈值',
     'group_prefetch_factor'),
    ('roll', 'roll', '实验 09 / ROLL', 'ROLL：一个旋钮贯穿 L1、L2、L3',
     'async_generation_ratio'),
    ('prime_rl', 'prime_rl', '实验 10 / prime-rl', 'prime-rl：平的图说明准入从未打开',
     'max_off_policy_steps'),
    ('prime_rl_lag', 'prime_rl_lag', '实验 11 / prime-rl', 'prime-rl：打开准入后上限才生效',
     'target_lag × max_off_policy_steps'),
    ('dressage', 'dressage', '实验 12 / Dressage', 'Dressage：按末尾版本过滤',
     'keep_versions'),
    ('nemo_windowed', 'nemo_rl', '实验 13 / NeMo-RL', 'NeMo-RL（windowed）：L1+L2+L3',
     'max_staleness_versions'),
    ('nemo_in_order', 'nemo_rl_in_order', '实验 14 / NeMo-RL',
     'NeMo-RL（in_order）：准入时就绑定训练轮次', 'max_lookahead_versions'),
]


def read_manifest(preset):
    """`points.tsv` as `[(panel, knob, run_dir)]`, in sweep order."""
    rows = []
    path = SWEEPS / preset / 'points.tsv'
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        panel, knob, run_dir = line.split('\t')
        rows.append((panel, knob, run_dir))
    return rows


def draw_sweep_panel(ax, points, cap_of):
    """One panel: stacked bars, the staleness line, the exceedance crosses."""
    import numpy as np
    levels = sorted({s for _, bd in points for s in bd.consumed_tokens})
    reasons = sorted({r for _, bd in points for r in bd.wasted_tokens})
    hatches = ('//', 'xx', '..', '\\\\', '++')
    xs = np.arange(len(points))
    bottom = np.zeros(len(points))

    for level in levels:
        heights = np.array([bd.consumed_tokens.get(level, 0) / bd.span for _, bd in points])
        ax.bar(xs, heights, .68, bottom=bottom,
               color=STALENESS_COLORS[min(level, len(STALENESS_COLORS) - 1)],
               edgecolor='none', label=f'staleness {level}')
        bottom = bottom + heights
    for i, reason in enumerate(reasons):
        heights = np.array([bd.wasted_tokens.get(reason, 0) / bd.span for _, bd in points])
        ax.bar(xs, heights, .68, bottom=bottom, color=WASTE_FILL,
               edgecolor=WASTE_EDGE, hatch=hatches[i % len(hatches)],
               linewidth=.7, label=f'丢弃：{reason}')
        bottom = bottom + heights

    ax.set_xticks(xs)
    ax.set_xticklabels([label for label, _ in points])
    ax.set_ylabel('吞吐 (tokens/s)', fontsize=22)

    twin = ax.twinx()
    twin.grid(False)
    twin.patch.set_visible(False)
    series = np.array([bd.max_staleness for _, bd in points], dtype=float)
    twin.plot(xs, series, color=GOLD, linewidth=1.8, zorder=3)
    caps = [cap_of(label) for label, _ in points]
    over = np.array([c is not None and v > c for v, c in zip(series, caps)])
    if (~over).any():
        twin.plot(xs[~over], series[~over], 'o', color=GOLD, markersize=6, zorder=4)
    if over.any():
        twin.plot(xs[over], series[over], 'x', color=RED, markersize=11,
                  markeredgewidth=2.4, zorder=5)
    twin.set_ylabel('实际最大 staleness', fontsize=21, color=GOLD)
    twin.tick_params(colors=GOLD, length=0, labelsize=20.16)
    twin.set_ylim(bottom=0)
    return levels, reasons
```

- [ ] **Step 2: Add the registration loop**

```python
def _cap_from_x(label):
    try:
        return int(label)
    except ValueError:
        return None


def make_sweep_figure(name, preset, number, title, knob_caption):
    def draw():
        rows = read_manifest(preset)
        panels = {}
        for panel, knob, run_dir in rows:
            try:
                bd = breakdown(run_dir)
            except (ValueError, FileNotFoundError) as exc:
                print(f'  skip {preset} {panel!r} {knob}: {exc}')
                continue
            panels.setdefault(panel, []).append((knob, bd))
        assert panels, f'No usable points for {preset}.'
        width = 1280 if len(panels) == 1 else min(2600, 620 * len(panels))
        c = canvas(f'sweep_{name}', width, 900, number, title,
                   f'横轴：{knob_caption} · 柱高为全量生成吞吐，实色分层为有效吞吐')
        fig = fig_for(c)
        span = (c.logical_w - 230) / len(panels)
        for idx, (panel, points) in enumerate(sorted(panels.items())):
            ax = axes_at(fig, c, 130 + idx * span, 250, span - 130, 400)
            draw_sweep_panel(ax, points, _cap_from_x)
            if panel:
                ax.set_title(panel, fontsize=22, loc='left', color=MUTED)
        embed_plot(c, fig)
        foot(c, ['柱高 = 全量生成吞吐；实色分层 = 按实际 staleness 的有效吞吐；阴影 = 生成后被丢弃',
                 '橙线 = 该次运行实际达到的最大 staleness（右轴）；红叉 = 实际 staleness 超过该旋钮自身设计的上限'])
        return c
    FIGURES[name] = draw


for _name, _preset, _number, _title, _knob in SWEEP_SECTIONS:
    make_sweep_figure(_name, _preset, _number, _title, _knob)
```

- [ ] **Step 3: Draw all thirteen**

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/ft_local/blog
python scripts/draw_simrl_experiments.py 2>&1 | tail -25
ls assets/simrl-staleness/sweep_*-blog.png | wc -l
```

Expected: thirteen `sweep_*` lines printed and `13` PNGs on disk. Any `skip` line names a point whose run is missing or has no consumed trajectory — investigate it against Task 7's log rather than accepting a figure with a hole.

- [ ] **Step 4: Cross-check three figures against the repo's own renderer**

The restyled figure must encode the same data as `srl-staleness-plot`. For `areal`, `trl` and `roll`, compare the drawn effective throughput against the repo table:

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
python - <<'PY'
from pathlib import Path
from srl.diagnosis.staleness import staleness_breakdown
from srl.telemetry.store import JsonlStore
ROOT = Path('outputs/simulate/staleness_throughput')
for preset in ('areal', 'trl', 'roll'):
    print(f'== {preset} ==')
    for line in (ROOT / preset / 'points.tsv').read_text().splitlines():
        if not line.strip():
            continue
        _, knob, run = line.split('\t')
        bd = staleness_breakdown(JsonlStore(Path(run) / "logs"))
        print(f'  knob={knob} genTP={bd.throughput:.0f} '
              f'effTP={bd.total_consumed_tokens/bd.span:.0f} maxS={bd.max_staleness}')
PY
```

Expected: these `genTP` values equal the bar heights in the corresponding restyled figures, and `maxS` equals the orange line's value at each x position. Spot-check by eye against the PNGs.

- [ ] **Step 5: Commit**

The blog tree is not under version control, so there is nothing to commit here. Confirm the files landed instead:

```bash
ls -la /apdcephfs_zwfy/share_303760348/lhy/ft_local/blog/assets/simrl-staleness/
```

---

### Task 14: Part III's analysis figures

**Files:**
- Modify: `/apdcephfs_zwfy/share_303760348/lhy/ft_local/blog/scripts/draw_simrl_experiments.py`
- Output: `assets/simrl-staleness/{l1_violations,ladder_l2_l3,matched_throughput,matched_throughput_cap10240}-blog.*`

**Interfaces:**
- Consumes: Task 12's helpers; Task 8's long runs; Tasks 5/7's ladder runs; Task 11's matched manifests.

- [ ] **Step 1: Add the III-1 per-batch violation figure**

```python
L1_ONLY = [('AReaL', 'areal', 'max_head_offpolicyness=1'),
           ('SkyRL', 'skyrl', 'max_staleness_steps=1'),
           ('NeMo-RL (ready_first)', 'nemo_rl_ready_first', 'max_staleness_versions=1')]
KNOB_VALUE = 1


@figure('l1_violations')
def l1_violations():
    """Per training batch, how much of it exceeded the knob the user set."""
    import numpy as np
    c = canvas('l1_violations', 1280, 1180, '实验 15 / L1 是否真能守住上限',
               '只有 L1 准入控制时，逐个训练 batch 的实际 staleness 构成',
               f'三个框架均设在最紧的 {KNOB_VALUE}，每次运行 50 个训练 batch')
    fig = fig_for(c)
    summary = []
    for idx, (label, preset, knob) in enumerate(L1_ONLY):
        per_step = consumed_by_step(JsonlStore(PART2 / 'l1_violations' / preset / 'logs'))
        steps = sorted(per_step)
        levels = sorted({s for counts in per_step.values() for s in counts})
        ax = axes_at(fig, c, 130, 250 + idx * 300, 1040, 240)
        bottom = np.zeros(len(steps))
        for level in levels:
            heights = np.array([per_step[s].get(level, 0) for s in steps], dtype=float)
            ax.bar(steps, heights, .92, bottom=bottom, edgecolor='none',
                   color=(RED if level > KNOB_VALUE
                          else STALENESS_COLORS[min(level, len(STALENESS_COLORS) - 1)]))
            bottom = bottom + heights
        over = sum(1 for s in steps if any(l > KNOB_VALUE for l in per_step[s]))
        summary.append((label, over, len(steps), max(levels)))
        ax.set_title(f'{label}（{knob}）　超限 batch：{over}/{len(steps)}　实际最大 staleness：{max(levels)}',
                     fontsize=23, loc='left', color=INK)
        ax.set_ylabel('trajectory 数', fontsize=21)
        if idx == len(L1_ONLY) - 1:
            ax.set_xlabel('训练 batch 序号', fontsize=22)
    embed_plot(c, fig)
    foot(c, [f'红色部分即 staleness 超过所设上限 {KNOB_VALUE} 的 trajectory，它们确实进入了训练',
             '每根柱子总高恒为 128 条，说明没有任何 batch 因为丢弃而变短'])
    for label, over, total, worst in summary:
        print(f'  {label}: {over}/{total} batches over knob, worst staleness {worst}')
    return c
```

- [ ] **Step 2: Add the III-3 ladder figure**

```python
LADDER = [('ready_first（仅 L1）', 'nemo_rl_ready_first', TEAL),
          ('weight_fifo（L1+L3）', 'nemo_rl_weight_fifo', BLUE),
          ('windowed（L1+L2+L3）', 'nemo_rl', GOLD)]
LADDER_KNOBS = [1, 2, 3, 4, 5]


@figure('ladder_l2_l3')
def ladder_l2_l3():
    """L3's and L2's marginal effects, inside one policy with identical L1."""
    import numpy as np
    c = canvas('ladder_l2_l3', 1280, 980, '实验 16 / L2 与 L3 的边际效应',
               'NeMo-RL 三个 sampler：L1 完全相同，逐层加上 L3 与 L2',
               '横轴：max_staleness_versions · 左图有效吞吐，右图实际达到的最大 staleness')
    fig = fig_for(c)
    eff_ax = axes_at(fig, c, 130, 260, 460, 420)
    stale_ax = axes_at(fig, c, 720, 260, 450, 420)
    width = .26
    for idx, (label, preset, color) in enumerate(LADDER):
        effs, stales, xs = [], [], []
        for k_idx, knob in enumerate(LADDER_KNOBS):
            run = SWEEPS / preset / f'p{knob}'
            try:
                bd = breakdown(run)
            except (ValueError, FileNotFoundError):
                continue
            xs.append(k_idx)
            effs.append(effective(bd))
            stales.append(bd.max_staleness)
        eff_ax.bar(np.array(xs) + (idx - 1) * width, effs, width,
                   color=color, edgecolor='none', label=label)
        stale_ax.plot(xs, stales, 'o-', color=color, linewidth=1.8,
                      markersize=7, label=label)
    for ax in (eff_ax, stale_ax):
        ax.set_xticks(range(len(LADDER_KNOBS)))
        ax.set_xticklabels([str(k) for k in LADDER_KNOBS])
        ax.set_xlabel('max_staleness_versions', fontsize=22)
    eff_ax.set_ylabel('有效吞吐 (tokens/s)', fontsize=22)
    stale_ax.set_ylabel('实际最大 staleness', fontsize=22)
    stale_ax.plot(range(len(LADDER_KNOBS)), LADDER_KNOBS, '--',
                  color=MUTED, linewidth=1.2, label='旋钮本身')
    stale_ax.legend(fontsize=18, frameon=False, loc='upper left')
    eff_ax.legend(fontsize=18, frameon=False, loc='lower right')
    embed_plot(c, fig)
    foot(c, ['三者的 L1 准入代码完全相同（_gate_window() 对这三个 sampler 返回同一个值），',
             '因此 weight_fifo 与 ready_first 之差即 L3 的效应，windowed 与 weight_fifo 之差即 L2 的效应'])
    return c
```

- [ ] **Step 3: Add the III-4 matched-staleness figure, parameterised on the cap**

```python
def make_matched_figure(name, tag, number, title, subtitle):
    def draw():
        import numpy as np
        bounds, per_bound = [1, 2, 3], {}
        for line in (PART2 / f'matched_{tag}' / 'matched.tsv').read_text().splitlines():
            if not line.strip():
                continue
            label, achieved, knob, versions, run = line.split('\t')
            if int(versions) != 10 or int(achieved) not in bounds:
                continue
            bd = breakdown(run)
            slot = per_bound.setdefault(int(achieved), {})
            if label not in slot or effective(bd) > effective(slot[label]):
                slot[label] = bd
        labels = sorted({l for slot in per_bound.values() for l in slot})
        c = canvas(name, 2200, 980, number, title, subtitle)
        fig = fig_for(c)
        ax = axes_at(fig, c, 150, 280, 1980, 420)
        width = .8 / max(1, len(labels))
        for idx, label in enumerate(labels):
            xs, effs, wastes = [], [], []
            for b_idx, bound in enumerate(bounds):
                bd = per_bound.get(bound, {}).get(label)
                if bd is None:
                    continue
                xs.append(b_idx + (idx - len(labels) / 2 + .5) * width)
                effs.append(effective(bd))
                wastes.append(bd.total_wasted_tokens / bd.span)
            color = SYSTEM_COLORS[idx % len(SYSTEM_COLORS)]
            ax.bar(xs, effs, width * .92, color=color, edgecolor='none', label=label)
            ax.bar(xs, wastes, width * .92, bottom=effs, color=WASTE_FILL,
                   edgecolor=WASTE_EDGE, hatch='//', linewidth=.7)
        ax.set_xticks(range(len(bounds)))
        ax.set_xticklabels([str(b) for b in bounds])
        ax.set_xlabel('实际达到的最大 staleness', fontsize=23)
        ax.set_ylabel('有效吞吐 (tokens/s)', fontsize=23)
        ax.legend(fontsize=18, frameon=False, ncol=4,
                  loc='upper center', bbox_to_anchor=(.5, 1.28))
        embed_plot(c, fig)
        foot(c, ['实色为有效吞吐；阴影为生成后被丢弃的 token 速率，不计入有效吞吐',
                 '横轴按实际达到的 staleness 对齐，不按旋钮取值；某框架在某个上限上没有柱子，表示它在本负载下到不了那个值'])
        for bound in bounds:
            ranked = sorted(per_bound.get(bound, {}).items(), key=lambda kv: -effective(kv[1]))
            print(f'  {tag} bound {bound}: ' + ', '.join(f'{k}={effective(v):.0f}' for k, v in ranked))
        return c
    FIGURES[name] = draw


make_matched_figure('matched_throughput', '38912', '实验 17 / 整体对比',
                    '相同实际 staleness 下，各框架的有效吞吐',
                    '横轴：实际达到的最大 staleness · response 上限 38912 token')
make_matched_figure('matched_throughput_cap10240', '10240', '实验 18 / 稳健性复核',
                    '同一对比在 response 上限 10240 下复跑',
                    '该上限完全落在训练 cost model 的拟合域内')
```

- [ ] **Step 4: Draw all four and record the orderings**

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/ft_local/blog
python scripts/draw_simrl_experiments.py \
  --only l1_violations ladder_l2_l3 matched_throughput matched_throughput_cap10240 \
  2>&1 | tee /tmp/task14.log | tail -30
```

Expected: four figure names printed with their sizes, plus the per-figure summary lines — the violation counts, and the per-bound rankings at both caps. Compare the two rankings against `/tmp/task11_ordering.txt` from Task 11 Step 4; they must agree, since both read the same runs.

- [ ] **Step 5: Verify every figure wrote its triple**

```bash
for f in workload_lengths verl_alignment l1_violations ladder_l2_l3 \
         matched_throughput matched_throughput_cap10240; do
  for ext in png svg editable.svg; do
    p="assets/simrl-staleness/${f}-blog.${ext}"
    [[ -s "$p" ]] || echo "MISSING $p"
  done
done
ls assets/simrl-staleness/*.png | wc -l
```

Expected: no `MISSING` lines, and 19 PNGs (13 sweep + 6 analysis).

- [ ] **Step 6: Commit**

The blog tree is not under version control, so there is nothing to commit here. Confirm the files landed instead:

```bash
ls -la /apdcephfs_zwfy/share_303760348/lhy/ft_local/blog/assets/simrl-staleness/
```

---

### Task 15: Write the post

**Files:**
- Create: `/apdcephfs_zwfy/share_303760348/lhy/ft_local/blog/simrl-staleness-blog.zh-CN.md`

**Interfaces:**
- Consumes: every preceding task's recorded numbers, and `assets/simrl-staleness/`.

- [ ] **Step 1: Collect every number the post will quote into one place**

```bash
cat /tmp/task5_ladder.txt /tmp/task7_tables.txt /tmp/task9_ladder.txt \
    /tmp/task10_admission.txt /tmp/task11_ordering.txt /tmp/task14.log \
    > /tmp/task15_numbers.txt
wc -l /tmp/task15_numbers.txt
```

Every quantitative claim in the post must appear in this file. A number that does not is not written.

- [ ] **Step 2: Write the post**

Structure, matching the approved spec:

- Title `# 异步 RL 框架的 Staleness，究竟怎么控制（二）？`, and an opening that restates post 1's first unanswered question.
- **Part I：实验方案** — why aligning ten real frameworks is not practical, so mechanisms are reproduced in one simulator; SimRL in one paragraph with a forward reference to its own post; the `verl_alignment` figure with the re-measured `srl-compare` agreement; the regime; the `workload_lengths` figure.
- **Part II：实验结果** — the metric (effective throughput = tokens that reached a training batch / span), then the how-to-read-the-figure paragraph (bar height = full generation throughput; blue = effective, keyed by staleness; hatch = discarded; orange line on the right axis = achieved max staleness; red cross = achieved exceeded the knob's own designed ceiling), then the flat-figure caveat. Then ten `<details class="framework-detail">` sections in post 1's order, each with its figure, its knob's mechanism, and which post-1 claim it confirms or complicates.
- **Part III：讨论** — the four questions, each anchored on its figure: III-1 on `l1_violations`, III-2 on the verl grid plus the attribution numbers, III-3 on `ladder_l2_l3`, III-4 on `matched_throughput` with `matched_throughput_cap10240` as the robustness check.
- **Part IV：小结** — what the measurements establish, and the forward reference to post 3's Reserve-Occupy protocol with the PSRL star request, mirroring post 1's closing.

Style rules, from the two existing posts: `$$...$$` for every inline number that is a quantity; `<details>` blocks for per-framework depth; figures as `[![alt](assets/simrl-staleness/<name>-blog.png)](assets/simrl-staleness/<name>-blog.png)`; a 源码说明 note giving the source-review date; no comparison between frameworks except where Task 11's matched-staleness arm licenses it.

Hard constraints on content:

- PSRL appears only in Part IV's forward reference. No PSRL result, no PSRL bar.
- Where a Task's measurement contradicted the outline's expectation (Task 8 Step 3's violation counts, Task 10 Step 1's monotonicity, Task 10 Step 3's verl-versus-TRL direction, Task 11 Step 4's ordering agreement), the post states the measured result. Do not restate an expectation the data did not support.
- The cap-38912 extrapolation caveat is stated once, in Part I's regime paragraph, with III-4's cap-10240 arm named as its answer.
- `prime_rl`'s flat figure is explained by `target_lag`, and the livelock at the loose end of `target_lag` is named rather than omitted.

- [ ] **Step 3: Check every figure reference resolves**

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/ft_local/blog
grep -oP '(?<=\()assets/simrl-staleness/[^)]+(?=\))' simrl-staleness-blog.zh-CN.md \
  | sort -u | while read -r p; do [[ -s "$p" ]] || echo "MISSING $p"; done
echo "refs checked"
```

Expected: no `MISSING` lines.

- [ ] **Step 4: Check every quoted number traces to a measurement**

```bash
grep -oP '\$\$[0-9][0-9.,]*\$\$' simrl-staleness-blog.zh-CN.md | tr -d '$' | sort -u > /tmp/task15_quoted.txt
wc -l /tmp/task15_quoted.txt
while read -r n; do
  grep -q -- "${n%%.*}" /tmp/task15_numbers.txt || echo "UNSOURCED $n"
done < /tmp/task15_quoted.txt
```

Expected: no `UNSOURCED` lines. A hit here means a number was written from expectation rather than from a run; remove it or re-measure it.

- [ ] **Step 5: Verify the three hard content constraints**

```bash
grep -n -i "psrl\|reserve-occupy\|reserve–occupy" simrl-staleness-blog.zh-CN.md
grep -n "38912\|10240" simrl-staleness-blog.zh-CN.md | head
grep -n -i "target_lag\|livelock\|死锁" simrl-staleness-blog.zh-CN.md
```

Expected: PSRL mentions confined to the closing section; the cap caveat present once in Part I with the cap-10240 arm referenced in Part III; `target_lag` and the livelock both discussed in prime-rl's section.

- [ ] **Step 6: Commit**

The blog tree is not under version control, so there is nothing to commit here.

- [ ] **Step 7: Record what changed about the series' claims**

In the SimRL repo, append to `examples/simulate/staleness_post2/README.md` a short section naming any post-1 claim this post's measurements complicated, and commit:

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
git add examples/simulate/staleness_post2/README.md
git commit -m "docs(simulate): record which post-1 claims the measurements complicated"
```

---

## Self-review

**Spec coverage.** Every spec section maps to a task: regime → 2; cap-38912 answer → 11; Part I method → 12; Part II metric/encoding → 13, and its stale-doc correction → 6; Part II lineup (13 figures) → 7, 13; prime-rl's flat figure and livelock → 7 Step 2, 15 Step 5; III-1 → 8, 14; III-2 → 10; III-3 ablations and `_CAP_RULES` → 5, 9, 14; III-4 and E8 → 11, 14; figure pipeline → 12; code-change list → 1-6; post → 15. The gates section lands in Task 4 (version count), Task 7 Step 3 (consumption), and Task 11's `awk` filter.

**Two items the spec listed that needed a task of their own and now have one:** the model-path blocker, found while measuring timings, is Task 1 — nothing in the spec runs without it. The `MODEL_PATH` constraint is also in Global Constraints.

**Placeholder scan.** No TBD/TODO. Every code step carries the code. The one step that does not show final content is Task 15 Step 2, where the deliverable is Chinese prose — it carries the full section structure, style rules and four hard content constraints instead, plus three verification steps that check the result mechanically.

**Type consistency.** `consumed_by_step` returns `dict[int, dict[int, int]]` in Task 3 and is consumed as a mapping with `.get`/`.values()` in Task 3 Step 6, Task 8 Step 3 and Task 14 Step 1. `StalenessBreakdown` gains `n_versions` as its sixth field in Task 4 and is constructed with it in that task's tests only; everywhere else it comes from `staleness_breakdown`. `breakdown(run_dir)` and `effective(bd)` are defined in Task 12 and used in Tasks 13 and 14. `FIGURES` / `figure()` are defined in Task 12 and registered into by Tasks 13 and 14 — Task 13 assigns `FIGURES[name]` directly from `make_sweep_figure` rather than using the decorator, which is consistent with Task 14's `make_matched_figure`.
