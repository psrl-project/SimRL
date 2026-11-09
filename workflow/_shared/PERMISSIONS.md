# Permissions

What each unit may create, change or must leave alone. `permissions.json` in this folder is the
source of truth and `scripts/tier_check.py` enforces it. This page explains the rules and the
reasoning. If the two disagree, the JSON wins and this page is wrong.

## Why this exists

`analysis` has to replay a `validate` row and get the same numbers, bit for bit. Adding a new
observation to the simulator is the one thing that can break that, and a change that looks like
observation can still alter scheduling.

Most new observation needs no edit to the simulator at all. A **reader** (`srl/diagnosis/readers/`)
turns telemetry into a new section of the diagnosis, a **probe** (`srl/diagnosis/probes/`) records an
observation the built-in streams lack, and a **figure** (`srl/visualizer/figures/`) draws one. Each
is a new file that registers itself, so none of them is a tier 1 change. Tier 1 remains for the
rare observation that needs a point inside a simulator method that no probe event covers.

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
`GATED_KEYS` of `workflow/analysis/scripts/replay.py`. The proof needs two trees at pinned
commits, the same `.so`, and the same environment. It is not built yet. Until it is, a tier 1 change
is reported by `tier_check.py` as `requires_noop_proof` and must not be merged.

### Tier 2

Everything not covered above, including:

- Deleting a file, or changing or deleting an existing line anywhere under `srl/`.
- Any file under `hard_forbidden`: scheduling, admission, routing, eviction, the cost models,
  `SimConfig` and the inventory, and the files that define the extension seams themselves (below).
  A create glob never overrides this list.
- Any path no rule mentions. The default is refuse.

## The extension seams

`analysis` extends diagnosis by adding files to three packages. The files that make a package work
are `hard_forbidden`, so extending a seam cannot change how the seam behaves.

| To add | Add a file to | It registers with | The seam it must not edit |
|---|---|---|---|
| A reader, a new section of `diagnosis.json` | `srl/diagnosis/readers/` | `@register_reader("name")` | `readers/base.py`, `readers/__init__.py` |
| A probe, a new observation written to `probe/<name>` | `srl/diagnosis/probes/` | `@register_probe("name")` | `srl/telemetry/probe.py`, `probes/__init__.py` |
| A figure | `srl/visualizer/figures/` | `@register_figure("name")` | `srl/visualizer/diagnosis.py`, `figures/__init__.py` |

Each package imports every module in it (`srl/_discovery.py`), so a new file needs no edit anywhere
else. An existing reader, probe or figure is not editable either: change behavior by adding a new one.

A probe is attached at replay time with `replay.run(row, root, trace_dir, probes=["name"])`. It fires
after a simulator method returns, reads frozen copies of the run, and writes only to its own stream. A
replay with probes must still reproduce the original row on every field `fidelity` gates. If it does
not, the probe changed the run and its records must not be used. `RunView.raw` hands a probe the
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

May add diagnosis capability, within the tiers above.

| May | Paths |
|---|---|
| Create (tier 0) | `workflow/analysis/experiments/*.py`, `workflow/analysis/reports/*.md`, `srl/diagnosis/probes/*.py`, `srl/diagnosis/readers/*.py`, `srl/visualizer/figures/*.py` |
| Append to | `workflow/analysis/memory/lessons.md`, `workflow/_shared/lessons.md` |
| Insert into (tier 1) | `srl/simulator/simulator.py`, `srl/telemetry/writer.py` |
| Write outputs under | `outputs/analysis/` |
| Must not touch | everything else under `srl/`, `workflow/validate/`, every `scripts/` and `reference/` folder, `conf/`, `examples/` |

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

- Files matched by `.gitignore`, which includes the generated `workflow/*/experiments/*.py`. A
  hidden driver is not a tier 2 change by diff. Whatever restricts what such a file may do has to
  live in the library it calls.
- Whether a probe or reader is harmless. A new file passes tier 0 whatever it does. Only the
  replay's fidelity gate shows that a probe left the run alone, and a reader cannot change a run
  because it only reads streams.
- Whether an inserted call is semantically harmless. The patterns make a harmful one hard to write,
  and the no-op proof is what actually shows it.
- Any file outside the repository.
