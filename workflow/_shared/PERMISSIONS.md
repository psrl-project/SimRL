# Permissions

What each unit may create, change or must leave alone. `permissions.json` in this folder is the
source of truth and `scripts/tier_check.py` enforces it. This page explains the rules and the
reasoning. If the two disagree, the JSON wins and this page is wrong.

## Why this exists

`analysis` has to re-run a `validate` row and get the same numbers, bit for bit. Adding a new
observation to the simulator is the one thing that can break that, and a change that looks like
observation can still alter scheduling.

Most new observation needs no edit to the simulator at all. A **reader** turns telemetry into a new
section of the diagnosis, a **probe** records an observation the built-in streams lack, and a
**figure** draws one. Each is a new file that registers itself, so none of them is a tier 1 change.
Tier 1 remains for the rare observation that needs a point inside a simulator method that no probe
event covers.

`analysis` writes these files as scratch under `workflow/analysis/experiments/`, the same way
`validate` writes its experiment scripts, and never into `srl/`. Whether one is worth keeping is a
decision for a person, and keeping it means moving it into `srl/diagnosis/` (see below).

## Tiers

| Tier | Meaning | Gate |
|---|---|---|
| 0 | A new file in an allowed place, or an append to a lessons file | None |
| 1 | A single observation call inserted into an observation file | No-op proof |
| 2 | Anything else | Refused |

### Tier 0

Creating a file that matches a `create` glob for the unit, or appending after the last existing
line of an `append_only` file. Append is checked exactly: the new text must start with the whole
old text.

### Tier 1

The fallback. Reach for a reader, a probe or a figure first. Tier 1 is for an observation that has to
happen inside a simulator method, between two statements, where `srl.telemetry.probe.HOOKS` has no
event. It means inserting lines into a file listed under `insert_only`. All of these must hold:

- No existing line is deleted or changed. A line replaced by a probe call is a deletion.
- Each inserted line is blank, a comment, or matches one of the `code_patterns`: a call
  `self._probe("name")`, or `self.probes.method(a, b)` with bare local names.
- No inserted code line contains a control-flow or assignment token (`if`, `for`, `return`, `=`, ...).
- Each inserted code line has the indentation of the nearest line above it containing the file's
  anchor, which keeps it in the same block as an existing telemetry call.

The `insert_only` files are the observation plumbing: `srl/simulator/simulator.py` and
`srl/telemetry/writer.py`. `simulator.py` also holds scheduling logic, so the path alone proves
nothing and the per-line rules are what make this tier sound.

A tier 1 change is not accepted until the no-op proof passes: with the call installed and no probe
registered, the run is bit-identical to the same run before the edit, on all nine fields in
`GATED_KEYS` of `workflow/analysis/scripts/rerun.py`. The proof needs two trees at pinned
fingerprints, the same `.so`, and the same environment. It is not built yet. Until it is, a tier 1 change
is reported by `tier_check.py` as `requires_noop_proof` and must not be merged.

### Tier 2

Everything not covered above, including:

- Deleting a file, or changing or deleting an existing line anywhere under `srl/`.
- Any file under `hard_forbidden`: scheduling, admission, routing, eviction, the cost models,
  `SimConfig` and the inventory, and the files that define the extension seams themselves (below).
  A create glob never overrides this list.
- Any path no rule mentions. The default is refuse.

## The extension seams

A reader, a probe and a figure each have two homes. The scratch directory is where `analysis` writes
them. The promoted package is where one lives once a person has decided to keep it.

| To add | Scratch (analysis writes here) | Promoted (a person moves it here) | Registers with |
|---|---|---|---|
| A reader, a new section of `diagnosis.json` | `workflow/analysis/experiments/readers/` | `srl/diagnosis/readers/` | `@register_reader("name")` |
| A probe, a new observation written to `probe/<name>` | `workflow/analysis/experiments/probes/` | `srl/diagnosis/probes/` | `@register_probe("name")` |
| A figure | `workflow/analysis/experiments/figures/` | `srl/visualizer/figures/` | `@register_figure("name")` |

The scratch directories are gitignored, like `validate`'s experiments. The analysis scripts load
every file in them at run time (`srl/_discovery.py`, called from `rerun.py` and `diagnose.py`), so a
scratch plugin needs no edit anywhere else. The promoted packages import every module in them, so a
promoted plugin needs none either.

`analysis` cannot create files in the promoted packages. They are outside its create globs, so
`tier_check.py` reports such a file as tier 2. The files that make each package work
(`readers/base.py`, `telemetry/probe.py`, `visualizer/diagnosis.py`, the `__init__.py` files) are
`hard_forbidden` for everyone, so extending a seam never changes how the seam behaves.

A registered name belongs to one place. Promoting a plugin means deleting its scratch copy, or the
two collide and the scratch file fails to import.

### Promoting a plugin

Promotion is a judgment, not a step the agent takes. Move a plugin when all of these hold:

- It has run on more than one real row and the re-run with it attached passed `fidelity` every time.
  For a probe, that is the evidence it does not disturb the run.
- Its output answered a question someone cared about, rather than describing one run.
- A test exists that runs it on a real simulation and checks it against something it did not read
  itself, the way `tests/test_diagnosis_examples.py` checks the shipped examples. A test that only
  checks the output has the right keys is not enough.
- Its name does not collide with an existing reader, probe or figure.

Then move the file, delete the scratch copy and commit the file with its test.

A probe is attached at re-run time with `rerun.run(row, root, trace_dir, probes=["name"])`. It fires
after a simulator method returns, reads frozen copies of the run, and writes only to its own stream. A
re-run with probes must still reproduce the original row on every field `fidelity` gates. If it does
not, the probe changed the run and its records must not be used. `RunSnapshot.raw` hands a probe the
simulator itself, and the fidelity gate is the only thing that checks what a probe does with it.

## Per unit

### validate

Writes experiment scripts and nothing else. It never changes code.

| May | Paths |
|---|---|
| Create | `workflow/validate/experiments/*.py`, `workflow/validate/reports/*.md` |
| Append to | `workflow/validate/memory/lessons.md`, `workflow/_shared/lessons.md` |
| Write outputs under | `outputs/simulate/` |
| Must not touch | all of `srl/`, `workflow/analysis/`, every `scripts/` and `reference/` folder, `conf/`, `examples/` |

### analysis

Writes readers, probes and figures as scratch files, and never creates a file in `srl/`.

| May | Paths |
|---|---|
| Create (tier 0) | `workflow/analysis/experiments/*.py`, `workflow/analysis/experiments/{readers,probes,figures}/*.py`, `workflow/analysis/reports/*.md` |
| Append to | `workflow/analysis/memory/lessons.md`, `workflow/_shared/lessons.md` |
| Insert into (tier 1) | `srl/simulator/simulator.py`, `srl/telemetry/writer.py` |
| Write outputs under | `outputs/analysis/` |
| Must not touch | everything else under `srl/`, `workflow/validate/`, every `scripts/` and `reference/` folder, `conf/`, `examples/` |

### proposal-reviewer

Reviews a proposal round and writes `record.json`, a working copy of the effective record, `review.json` and
`contracts.json` into its scratch directory `workflow/proposal/reviewer/experiments/<workspace>-<n>/`, which is
gitignored. The scratch directory and the lessons appends below are in the main checkout, not in the round's
workspace. It creates nothing on the tracked tree.

| May | Paths |
|---|---|
| Append to | `workflow/proposal/memory/lessons.md`, `workflow/_shared/lessons.md` |
| Must not touch | everything else |

### proposal

Implements one non-interactive proposal round. It writes inside its dev workspace, which is gitignored, so the
checker does not see any of it. On the main tree it may only append to the two lessons files.

| May | Paths |
|---|---|
| Write inside | the round's dev workspace, `workflow/_shared/workspaces/<name>/` |
| Append to | `workflow/proposal/memory/lessons.md`, `workflow/_shared/lessons.md` |
| Must not touch | everything else on the main tree |

Its two `PreToolUse` hooks refuse the rest at the tool itself: the write guard allows an edit inside the workspace and
an append to those two files, and the command guard refuses the irreversible accidents and the main session's
commands. Neither hook is a sandbox, since Bash can redirect anywhere and any script the agent writes can run, so the
main session takes a `tier_check snapshot` before the dispatch and runs `check --unit proposal` after it. That pair,
not the hooks, is what catches a write to the main tree.

## Path classes of a proposal round

`proposal_scope` in `permissions.json` classifies what a round's diff touched, first match winning:
`measuring_stick`, `engine`, `cost`, `workload`, `behavior` (the rest of `srl/`), `tests` and `docs`. A path none of
them matches is `other`, which the reviewer always fails. The classes block nothing inside the round's workspace.
`proposal check` reports them and refuses engine sources changed without the compiled engine or the reverse, and
`proposal judge` marks any change under `measuring_stick` as `needs_human`. `tier_check.py self-test` checks the
classes are listed in that order and that every path they name exists.

## Using the checker

```bash
python workflow/_shared/scripts/tier_check.py snapshot --state-dir /tmp/simrl_tier/<session>
# ... the unit works ...
python workflow/_shared/scripts/tier_check.py check --unit analysis --state-dir /tmp/simrl_tier/<session>
python workflow/_shared/scripts/tier_check.py self-test
```

Take the snapshot before the unit changes anything. The check compares the tree now to the snapshot,
so files that were already dirty are not charged to the unit. The state directory keeps its own
git objects and never writes `.git/objects`. A non-empty `blocking` list means exit code 1.

## What the checker cannot see

- Untracked files matched by `.gitignore`, which includes the generated `workflow/*/experiments/*.py`. A
  hidden driver is not a tier 2 change by diff. Whatever restricts what such a file may do has to
  live in the library it calls.
- Whether a scratch plugin is harmless. Its directory is gitignored, so the checker does not see it
  at all. Only the re-run's fidelity gate shows that a probe left the run alone, and a reader cannot
  change a run because it only reads streams.
- Whether an inserted call is semantically harmless. The patterns make a harmful one hard to write,
  and the no-op proof is what actually shows it.
- Any file outside the repository.
