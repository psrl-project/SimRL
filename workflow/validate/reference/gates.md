# Gates

A result is reportable only if it passes every gate. Gates exist because each one has already
produced a wrong speedup in this repo.

## Hard gates

### G1. Run completed

The run consumed every version it was asked for: `versions_done == n_versions`, and the result is
not livelocked. A run that stops early divides a smaller workload by a smaller span and can score
arbitrarily well.

### G2. Consumed groups

`consumed_groups == batch_size * n_versions`.

Why: consuming fewer groups means the scheduler stalled or the fleet drained, not that it was fast.
A stall shows up here first.

### G3. Tokens per group

`tokens_per_group` within 1% of the same point's control arm.

Why: a scheduler that reorders which groups are consumed can finish the same number of groups on a
different mix of lengths. Shorter mixes finish sooner for reasons unrelated to the improvement under
test. This gate has flagged real regressions.

### G4. Treatment differs from control

The treatment arm's result is not byte-identical to the control's.

Why: an identical result almost always means the flag never reached the code path. Both arms ran
the baseline. Report the wiring bug and fix it before reading anything into the comparison.

### G5. Same code

`gate_same_code` over every row of the comparison. Each row's `code.fingerprint` is present. Rows are grouped by the
workspace their arm was declared in with `gates.py combine --workspace <arm>=<workspace>`, every arm in one group when
nothing was declared, and each group carries exactly one fingerprint. For declared arms, each row's `code.root` is the
directory its arm was declared in, and the declared directories and the recorded roots must be absolute paths, since a
relative one would resolve against the directory `combine` runs in. Rows are never grouped by arm, since that would let
an edit between two arms of one workspace pass.

Why: another session editing `srl/` or rebuilding the extension changes the model under a running sweep. A
fingerprint is the hash of every tracked source, of the tracked compiled engine and of the untracked files git does not
ignore, with `docs/`, `notes/`, `tests/` and `*.md` left out, so rows on one fingerprint ran on one `srl`. It does not
cover the gitignored experiment scripts, nor the gitignored data a workspace links from the main checkout,
`third_party/` and the `psrl` it provides included. Rows of one workspace whose code differs by one source file fail
even when the change is irrelevant, so the arms of one workspace run with no edit between them. Two workspaces hold
different code on purpose, and the report names the fingerprint of each.

### G6. Same driver

`gate_same_driver` over every row of the comparison: each row's `rerun.script_sha256` is present, and all are equal.

Why: the experiment script is gitignored, so the fingerprint does not see it, and each workspace holds its own copy
from the moment it was made. Two sides built by two versions of the script measure different things under one name.
The driver's digest is taken when the process starts, and `rerunspec.attach` refuses to write rows for a driver whose
bytes changed while it ran.

## Baseline discipline

Not gates on a single result, but on the set of results.

- **Controls run in the same session.** Same workload, same model, same TP, and the same code, or two declared
  workspaces whose fingerprints the report names.
- **Static caps are swept fresh at every point.** A cap that was best elsewhere is a starting point,
  not a baseline. Use the same grid at every point.
- **Report the deployable baseline and the oracle separately.** The deployable one is a single fixed
  configuration applied to every point. The per-point best is an oracle and exists only to show how
  much headroom a per-point choice would buy.
- **Knobs tuned on the reported points do not count as generalization.** If a value was chosen
  using a point, generalization must be shown on points that played no role in choosing it.

## Failed results

List each failed point and the gate it failed, then leave it out of every table and mean. Do not
annotate a failing row and keep it in the aggregate.
