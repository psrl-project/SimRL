# Workflow

Each subfolder is one validation unit that can be handed to a subagent and run end to end.

| Folder | What it does |
|---|---|
| `validate/` | Decide whether a scheduling or system change improves end-to-end performance, using real simulator runs. |
| `analysis/` | Diagnose where span goes in one run. Replays a selected `validate` row with full telemetry and attributes its idle time. |
| `_shared/` | Not a unit. The lessons every unit reads, and the permissions that say what each unit may change. |

## Conventions

- A unit is self-contained: its `SKILL.md` is the entry point, its `scripts/` hold the code, its `reference/` holds the facts an agent needs.
- `.claude/skills/<name>/SKILL.md` and `.claude/agents/<name>.md` are thin pointers to the unit's `SKILL.md`, because only those paths are discovered automatically. Keep the content in `workflow/` and never duplicate it.
- Generated experiment scripts go in the unit's `experiments/`, which is gitignored.
- Results go under `outputs/`, never into `workflow/`.
- Paths come from the repository root (derived from the file location) or from `SIMRL_WORKSPACE`,
  the directory that holds `env/` next to the checkout. Never write an absolute path. A missing
  variable is an error, not a fallback.

## Code identity

Every command that imports `srl` runs through `workflow/_shared/scripts/codepin.py`. Snap once, then run every
command of one comparison on that commit:

    python workflow/_shared/scripts/codepin.py snap
    python workflow/_shared/scripts/codepin.py run --commit <that commit> -- <command>

`snap` commits the working tree (tracked files, untracked files that are not ignored, and the gitignored experiment
drivers) under `refs/simrl/code/<sha>` and prints the commit. `run --commit` builds a clean worktree for it under
`workflow/_shared/trees/<sha12>` (gitignored) and starts the command there with that tree first on `PYTHONPATH`.
Snap after the change in `srl/` and the experiment script are written, since the commit holds neither before that,
and snap again only when you mean to change the code: an edit to either after the snap needs a new snap and a
rerun of every arm. Two commands of one comparison that each snapshot get two commits
as soon as anything in the checkout changed between them, such as a draft, a lessons file or another session's work,
and gate G5 then fails after the compute is spent. `run --snap` snapshots and runs in one step, for a single one-off
command. The conda environment's editable install maps `srl` to one fixed directory, which wins unless `PYTHONPATH`,
`python -m` or `python -c` from the repository root, or `pytest` under this repository's `pythonpath` setting,
overrides it.

`--root` names the checkout whose code is pinned. `--tools` names the checkout that supplies what is not code: the
gitignored experiment drivers, which `snap` adds to the snapshot when `--root` has none at that path, and the
scratch plugins of the analysis unit, which a pinned command reads (`SIMRL_TOOL_ROOT`). It defaults to `--root`.
A development worktree is a fresh checkout without those ignored files, so pin it with
`codepin.py --root <worktree> --tools <main checkout> snap`. A driver the worktree has itself wins, a driver its
`HEAD` tracks is never taken from `--tools` (so a deleted one stays deleted), a driver is never taken where it would
replace a file or a directory that git tracks or would add, and a `--tools` that is not a directory is an error.

The command's working directory is the pinned tree. Results go under `outputs/` (linked to the shared one) or to an
absolute path outside the tree, because a relative `--out` writes into the tree and the next launch of that commit
reports the files git does not ignore and refuses to run. Files git ignores (`*.jsonl`, `*.png`, `*.log`, `logs/`)
written into a tree are neither reported by the next launch nor kept by `gc`, so results belong under `outputs/` or
at an absolute path outside the tree. Use paths relative to the tree for scripts and for `simulate.sh`, never an
absolute path into your own checkout. A process that calls `launched_identity()` refuses when `srl`, `codepin`,
`gitwt` or the main script come from outside the pinned tree. A main script counts as outside when it lies in the
checkout you started from (`--root`) or in the tools checkout (`--tools`), so an installed `pytest` is fine. A process
that writes a manifest refuses when `srl` does. A `validate` driver calls `launched_identity()` itself, as `smoke.py`
does, because `replayspec.attach` only requires the identity it returns. A plain script that does none of this is not
stopped, so always use paths relative to the tree.

These are the limits of the pin:

- A pinned tree that git cannot read, because its `.git` file is dangling or deleted or its registration is gone, is
  rebuilt and loses whatever it held.
- A tree locked by hand with `git worktree lock` is treated as a killed build and rebuilt.
- The per-commit lock is an `flock`. It excludes processes on one machine, and whether it excludes across machines on
  the shared filesystem is not verified, so do not build the same commit from two machines at once.
- A driver that is a symlink is snapshotted as a symlink, so a symlinked driver, borrowed or not, still points outside
  the pinned tree and runs code from there. When the driver calls `launched_identity()`, the guard refuses it only if
  the link points into the checkout you started from (`--root`) or the tools checkout (`--tools`), because the main
  file resolves through the link. A link to anywhere else is not stopped, and the run's code is then outside the
  commit. A driver that never calls it is not stopped either.
- `--tools` is read by `snap` and `run` only. `materialize`, `gc` and `identity` ignore it, and it is checked only for
  being a directory.
- Hydra `--multirun` writes `multirun/` into the working directory, which is the tree, so under `codepin` pass
  `hydra.sweep.dir=outputs/<name>`.

A `validate` row records `code` (the `commit`), a run bundle's manifest records the same, and a replay or
zoom refuses a row or bundle recorded on a commit other than the one the process is pinned to. The
commits and the trees both live in the shared repository, so a row can be replayed from any machine that
mounts this checkout. Scratch plugins of the analysis unit are read from the tool root (`--tools`, by default
`--root`), not from the pinned tree, and are not part of the snapshot. The `code` of a converted real run (`verl` or
`psrl`) names the commit of the process that converted it, not of the run, and nothing checks it.

Trees are about 60 MB each and are not removed automatically. Run
`python workflow/_shared/scripts/codepin.py gc --older-than-days N` now and then. It removes trees not launched
recently, skips a tree another process is building or that holds changes, and never removes a commit's ref. It
protects a tree a command is running in only by the age of its `.used-` marker, so N must exceed the longest run
and `--older-than-days 0` is unsafe while anything runs on that trees directory. It stops at the first tree it
cannot remove and names it. A tree that holds nothing you need is removed with `git worktree remove --force <tree>`,
never with `git worktree prune`, which deregisters every worktree whose directory is missing on the machine
running it, including those of other machines.

## Handoffs

```
main ──(change, control, points)──▶ validate ──▶ outputs/simulate/<exp>/summary.json
main ──(summary.json [+ row ids])──▶ analysis ──▶ outputs/analysis/<exp>/<row>/{diagnosis.json, figures/, report.md}
main reads the diagnosis, designs the next change, and goes back to validate
```

The two units never call each other. Each reads inputs the main session passes as a file path or
row selection, and writes outputs under `outputs/` for the main session to read back. `validate`
never knows `analysis` exists, and `analysis` never re-runs a sweep, it only replays rows it is
given.

## Adding a unit

1. Create `workflow/<unit>/SKILL.md` with the non-negotiable rules first, then the steps, then a
   reference table. Move facts into `reference/`, deterministic work into `scripts/`.
2. Add a `scripts/preflight.py` if the unit depends on the environment. Make it read-only and exit
   non-zero on a blocking failure.
3. Put the agent prompt in `workflow/<unit>/AGENT.md` (input contract, output contract, stop
   conditions) and cross-run lessons in `workflow/<unit>/memory/`. A lesson belongs in
   `workflow/_shared/lessons.md` instead when it passes the three tests at the top of that file.
   Add the unit to `workflow/_shared/permissions.json`, and have its agent take a
   `tier_check.py snapshot` first and run `check` before it returns.
4. Add the two pointers: `.claude/skills/<name>/SKILL.md` and `.claude/agents/<name>.md`. They hold
   only frontmatter (the agent's `skills:` preloads the pointer skill) and one line naming the
   file in `workflow/`. Do not use the `memory:` frontmatter field, it writes under `.claude/`.
