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

Every command that imports `srl` runs through `workflow/_shared/scripts/codepin.py`:

    python workflow/_shared/scripts/codepin.py run --snap -- <command>

`--snap` commits the working tree (tracked files, untracked files that are not ignored, and the
gitignored experiment drivers) under `refs/simrl/code/<sha>`, builds a clean
worktree for it under `workflow/_shared/trees/<sha12>` (gitignored) and starts the command there with that tree first
on `PYTHONPATH`. `--commit <sha>` reuses an existing commit. The conda environment's editable install
maps `srl` to one fixed directory, which wins unless `PYTHONPATH`, `python -m` or `python -c` from the
repository root, or `pytest` under this repository's `pythonpath` setting, overrides it.

A `validate` row records `code` (the `commit`), a run bundle's manifest records the same, and a replay or
zoom refuses a row or bundle recorded on a commit other than the one the process is pinned to. The
commits and the trees both live in the shared repository, so a row can be replayed from any machine that
mounts this checkout. Scratch plugins of the analysis unit are read from the checkout `codepin` was started
in, not from the pinned tree, and are not part of the snapshot. The `code` of a converted real run (`verl` or
`psrl`) names the commit of the process that converted it, not of the run, and nothing checks it.

`python workflow/_shared/scripts/codepin.py gc --older-than-days N` removes trees not launched recently and
never removes a commit's ref.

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
