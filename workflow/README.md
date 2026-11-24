# Workflow

Each subfolder is one unit. `validate` and `analysis` are validation units that can be handed to a
subagent and run end to end. `proposal` is read by the session that talks with the person instead: it
asks for the mode first, runs its interactive design with them, then dispatches the reviewer, `validate` and
`analysis` itself.

| Folder | What it does |
|---|---|
| `proposal/` | Turn an idea for a change to `srl/` into a tested change in a dev workspace, reviewed by an independent agent whose contracts are recomputed from `validate`'s rows, judged, and closed as merged, discarded or kept. Interactive, or non-interactive with a budget and a write guard. Read by the session that talks with the person. |
| `validate/` | Decide whether a scheduling or system change improves end-to-end performance, using real simulator runs. |
| `analysis/` | Diagnose where span goes in one run. Re-runs a selected `validate` row with full telemetry and attributes its idle time. |
| `_shared/` | Not a unit. The lessons every unit reads, and the permissions that say what each unit may change. |

## Conventions

- A unit is self-contained: its `SKILL.md` is the entry point, its `scripts/` hold the code, its `reference/` holds the facts an agent needs.
- `.claude/skills/<name>/SKILL.md` and `.claude/agents/<name>.md` are thin pointers to the unit's `SKILL.md`, because only those paths are discovered automatically. Keep the content in `workflow/` and never duplicate it.
- Generated experiment scripts go in the unit's `experiments/`, which is gitignored.
- Results go under `outputs/`, never into `workflow/`.
- Paths come from the repository root (derived from the file location) or from `SIMRL_ENV_HOME`,
  the directory that holds `env/` next to the checkout. Never write an absolute path. A missing
  variable is an error, not a fallback.

## Code identity

A result has to name the code that produced it. Three facts get in the way. The conda environment's editable install
maps `srl` to one fixed directory, so where a script is started does not decide which `srl` it imports: that directory
wins unless `PYTHONPATH`, `python -m` or `python -c` from the repository root, or `pytest` under this repository's
`pythonpath` setting overrides it. A run reads code off disk for hours, so an edit in the middle changes the model under
it. And the experiment scripts are gitignored, so no commit holds them. A run therefore starts in a directory that holds
one state of the code, with that directory first on `PYTHONPATH`. That directory is a workspace, or the main checkout
(`root`). A workspace is a git worktree with the code at one commit, a copy of the gitignored experiment scripts, and
links to the shared data.

### The fingerprint

A run's identity is a fingerprint: the git tree hash of the working state of the directory it ran in, which is the
tracked files plus the untracked files git does not ignore. `docs/`, `notes/`, `tests/` and every `*.md` are left out,
since none of them can change what a run does and the main checkout is shared with other sessions that write notes
while a run is going. Gitignored files are not in it either, the experiment scripts included. The fingerprint is
recorded as `code.fingerprint` on every `validate` row and in every manifest, next to `code.root`, the directory the
run used. It is not a commit. No commit is made, no ref is written and no index or branch is touched, so nothing keeps
it alive. It answers two questions: whether two outputs came from the same code, and whether the code moved while a
command ran. Equal content gives an equal fingerprint, whichever directory it was taken in.

`cd workflow/_shared/scripts && python -m workspace.identity fingerprint` prints the fingerprint of the code at `--root`
(default: this checkout) without running anything.

### Running a command

Every command that imports `srl` starts through `python workflow/_shared/scripts/workspace run <workspace|root> --
<command>`. It is the only form of `run`. `--root <checkout>` before the subcommand names any checkout of the
repository, and workspaces always live in its main checkout. `run`:

1. takes the fingerprint of the target and prints `workspace: running on <fingerprint>` to stderr,
2. starts the command with the target as its working directory and first on `PYTHONPATH`, `SIMRL_CODE_FINGERPRINT` set
   to the fingerprint and `SIMRL_CODE_ROOT` set to the target,
3. takes the fingerprint again and compares.

`run root -- <command>` runs in the main checkout where it stands. `run <name> -- <command>` runs in the dev workspace
`<name>` where it stands, links the shared data the workspace lacks first, and records `last_used` afterward. A command
never runs on a copy: what it reads is what is on disk, so an edit made while it runs is a change of the code under it.
That is what the second fingerprint detects. When it differs, `run` names up to five of the changed paths on stderr and
exits 70 whatever the command returned, because the results are not tied to the fingerprint it announced. A renamed
file is listed under both names. Exit 70 means the code changed during the run, and a command that itself exits 70
cannot be told apart from it. The compare sees a change of content, not of `HEAD`: a command that only commits what the
tree already held changed nothing.

The working directory of the command is the target. Results go under `outputs/`, which is linked to the main
checkout's `outputs/`, or to an absolute path outside the workspace. Use paths relative to the workspace for scripts and
for `simulate.sh`, never an absolute path into your own checkout. Hydra `--multirun` writes `multirun/` into the working
directory, so pass `hydra.sweep.dir=outputs/<name>`.

A process that calls `identity.launched_identity()` refuses when it was not started by `run`, or when `srl` or its
compiled engine came from outside the tree it is pinned to, so an installed `pytest` is fine. A process that writes a
manifest refuses when `srl` came from outside that tree. A `validate` driver calls `launched_identity()` itself, as
`smoke.py` does, because `rerunspec.attach` only accepts the identity it returns. A plain script that does none of
this is not stopped, so always use paths relative to the workspace. A `validate` row records `code`, a run bundle's
manifest records the same, and `rerun` and `zoom` refuse a row or bundle whose `code.fingerprint` differs from the one
the process is pinned to. The `code` of a converted real run (`verl` or `psrl`) names the fingerprint of the process
that converted it, not of the run, and nothing checks it.

### Comparing arms

A comparison runs its arms in one workspace, or in two workspaces each at its latest state. Every row records its
fingerprint and the directory it ran in (`code.root`), and gate G5 checks them per workspace: the rows of the arms
declared in one workspace carry one fingerprint, and every row ran in the workspace its arm was declared in. A
comparison that declares nothing is in one workspace.

In one workspace, two arms with no edit between them already share a fingerprint. Start the arms from one `run` when
you can, since the compare after it then covers every arm and exit 70 reports an edit made between them. An edit to
`srl/` or to any tracked or untracked file between two arms gives them two fingerprints, and G5 fails after the compute
is spent, so finish the change before the first arm starts. Edits to `docs/`, `notes/`, `tests/` and `*.md` do not count.

Across two workspaces, each side is its own `run`, because one Python process imports one `srl`. The experiment script
runs only that side's arms with `--arms <arm,...> --rows-out <file>`, and
`python workflow/validate/scripts/gates.py combine <file> <file> --control <arm> --workspace <arm>=<workspace> ... --out <summary.json>`
gates the rows together and records which workspace each arm ran in. `combine` imports no `srl` and runs directly.
`root` may be one of the workspaces. It runs the main checkout as it stands, uncommitted edits of other sessions
included, so say so in the report when `git status` shows any. The experiment script is gitignored and not in the
fingerprint, so every row records the sha256 of the driver that built it, and the gate `same_driver` requires one value
across the comparison: both workspaces must hold the same copy of the script. A workspace made earlier lacks `--arms`
and `script_sha256`, so bring each workspace used as a side up to date first, with `git merge` of the main branch run
inside that workspace.

`combine` writes `summary.json` whenever its inputs are valid, a failed control included. Its top-level keys are `rows`,
`summary`, `gates`, `workspaces` (`{arm: {"name", "path"}}` for the arms in the rows, taken from the declarations or,
when nothing was declared, from each row's `code.root`), `ok` and `control_failures`. It exits 0 when every gate passed,
1 when any did not, and 2 on an input error. Once its arguments parse, and before it reads any input, it removes an
existing `--out`, so that an older summary never passes for the current one, and `--out` may not be one of the rows
files. When any `--workspace` is given it must declare every arm in the rows and no other. One rows file per point per
side is enough, and a `row_id` that appears twice across the files is an input error.

### Re-examining an output

An output can be examined again only while its workspace still holds the code that produced it. `rerun` re-runs a row on
the current code of the workspace it is started in, and `zoom` re-runs a span of a bundle the same way. Each compares the
fingerprint the row or bundle recorded with the one the process is pinned to and stops with a message naming both when
they differ. The answer is then to produce the output again on the code as it stands. Once a workspace is merged or
discarded its directory is gone, and a row recorded in it can be re-examined only in a workspace whose code has the same
fingerprint.

### Dev workspaces

A dev workspace has its own branch and a registry entry, and stays until a person agrees to remove it. The commands:

- `workspace new <name> --from <root|parent> --why "<one line>"` makes `workflow/_shared/workspaces/<name>` on a new
  branch `ws/<name>` at the head of its parent, registers it in `WORKSPACES.md` and prints its path. The name is
  lowercase letters, digits and hyphens starting with a letter or digit, is not `root`, and is never reused, closed
  workspaces included. A parent that is a workspace must be on its own branch, hold no uncommitted changes and sit where
  `new` froze it. From root, `new` warns when the main checkout holds uncommitted paths, which the new workspace does
  not get. At most `max_live` workspaces are live, 8 unless the header of `WORKSPACES.md` says otherwise.
- `workspace ls [--json]` lists root and the registered workspaces with their parent, status, whether they are frozen,
  whether they are clean, how many commits they are ahead and how long they have been idle. With `--json`, every dev
  workspace's row also holds `notes` (every note, oldest first). An active workspace's row additionally holds
  `summary` (the commits since its fork point, the files they touched and any uncommitted change, read from git when
  `ls` runs), `can_fork` and `can_merge` (each `{"ok", "reasons"}`, the cheap checks the guard runs), and
  `already_in_parent` (whether its head already sits in its parent's head).
- `workspace check` compares the registry with git and the disk, repairs nothing, and exits 1 when it found a problem.
  Each problem is a sentence. A worktree or a branch that no registry entry owns comes with the commands that clear it.
  It also counts the other worktrees of the repository, which it never touches.
- `workspace candidates [--json]` lists the active leaves that can be merged or discarded, most idle first.
- `workspace note <name> "<text>"` appends a stamped line to the notes of the workspace.
- `workspace merge <name> [--yes]` merges the live dev workspace `name` into its direct parent with a merge commit, or
  prints the plan without `--yes`. With `--yes`, the order is: the merge itself (skipped when the child's head is
  already an ancestor of the parent's head, either because it has made no commit since the fork or because it reached
  the parent some other way, such as a merge made outside the tool), one registry write that closes the entry, adds a
  note to the parent and updates the parent's freeze, then the removal of the child's worktree, its branch and its
  local trace directory. A refusal or a found conflict changes nothing.
- `workspace discard <name> [--yes]` discards the live dev workspace `name`, or prints the plan without `--yes`. With
  `--yes`, the order is: the sha the branch points at, the removal of the worktree and of the branch, the removal of the
  local trace directory, then one registry write that closes the entry and updates the parent's freeze. A refusal
  changes nothing.
- `workspace allows --cwd <dir> <path> [path ...]` says whether an agent working in `dir` may write the paths. Returns
  0 when it may, 2 otherwise. `dir` in root always returns 2, since root is not a place an agent writes. Only a path
  inside the active dev workspace that `dir` is in can return 0.

Here `workspace` stands for `python workflow/_shared/scripts/workspace`.

A dev workspace holds its branch `ws/<name>`, a copy of the gitignored experiment scripts of its parent
(`workflow/validate/experiments/**/*.py` and `workflow/analysis/experiments/**/*.py`, which covers the `probes/`,
`readers/`, `figures/` and `standalone/` scripts under the latter), and links to the main checkout's `outputs/`,
`third_party/*` and `examples/workload/*.jsonl`. The scripts are copied once, when `new` makes the workspace, and
nothing refreshes them afterward: a script written in one workspace does not reach another, and a script written in the
main checkout after `new` is not in the workspace. The shared data is linked, never copied. Probes, readers, figures
and standalone scripts are loaded from `workflow/analysis/experiments/` of the workspace the command runs in, so write
one in that workspace.

### Closing a workspace

`merge` and `discard` are the way a dev workspace ends. Always after the user agrees: run the command without `--yes`
first, show the plan, and only run it again with `--yes` once the user agreed to that plan.

`merge <name> [--yes]` merges a leaf into its direct parent with a merge commit a person can revert with one command. It
refuses when the workspace is not a leaf, its directory is missing, another branch is checked out, it holds an
uncommitted change, a command is running in it, or the parent cannot take the merge (root needs a clean checkout with a
branch, a workspace parent needs the same plus its frozen head and no command running in it). A merge that would
conflict is refused with the git command needed to resolve it in a separate session. When the child's head is already
an ancestor of the parent's head, nothing is merged and the entry is closed as already merged. Either way, closing
removes the worktree, the branch, and the workspace's local trace directory under `/tmp/simrl_analysis/`.

`discard <name> [--yes]` throws a leaf away. It asks less than `merge`: the workspace may hold any uncommitted change and
need not be on its own branch, but it must still be a leaf with no command running in it. The plan names every
uncommitted path that will be lost and every commit that exists only on the workspace's branch, which becomes
unreachable once the branch is removed. Discarding removes the worktree, the branch and the local trace directory, and
closes the entry.

#### When a command cannot finish

Each command writes in a fixed order, so a `kill -9` leaves a state that depends on where it landed.

- `new` creates the branch, then the worktree, and saves the registry entry last. A kill in between leaves a branch
  or a worktree that no entry owns, and `new` refuses the same name until they are cleared.
- `merge` merges, saves the registry entry as closed, and only then removes the worktree, the branch and the local
  trace directory. A kill after the save leaves a worktree and a branch that no active entry owns.
- `discard` removes the worktree, the branch and the local trace directory first and saves the registry entry as
  closed last. A kill in between leaves an active entry whose directory is gone. Run `discard <name> --yes` again to
  finish it, and `check` reports it as a missing directory until then.

For a worktree and a branch that no entry owns, `check` names each and prints the exact commands that clear them:
`git worktree remove --force --force <path>`, then `git branch -D <branch>`. Never run `git worktree prune` instead,
which deregisters every worktree whose directory is missing on the machine running it, including those of other
machines.

### Exit codes

`workspace` exits 0 on success and 2 on a usage error. `new` exits 3 when the limit of live workspaces is reached.
`check` exits 1 when it found a problem. `merge` and `discard` exit 1 when refused, a conflicting `merge` included.
`allows` is the one command that does not exit 1 on failure: it exits 2 on a refusal and on any error that stops it from
deciding, so nothing that is not a clean yes reads as 0. Every other command exits 1 when a workspace, the registry or
git fails. `run` also exits with:

- the exit code of the command, or `128 + n` when the command died of signal `n`;
- 70 when the code changed during the run;
- 127 when the command is not found and 126 when it cannot be executed;
- 1 when a step after the command ran fails, such as recording the run or taking the second fingerprint, and the message
  then says what the command returned.

### Limits

- The check after a run detects an edit made during the run and does not prevent it. It does not see an edit that was
  made and reverted inside one run, a file git ignores, a `docs/`, `notes/`, `tests/` or `*.md` path, or a regular file
  written where a linked path (`outputs`, `third_party/*`, `examples/workload/*.jsonl`) should be, since those paths stay
  ignored whatever is on disk at them. Two commands running at once in one workspace cannot tell their own edits from
  each other's.
- The fingerprint covers what git sees. The experiment scripts under `workflow/{validate,analysis}/experiments/` are
  gitignored, so editing one does not change the fingerprint, and two arms run with two versions of a driver carry the
  same one. A driver that a result depends on is named in the row's `rerun.script`, so keep its content beside the
  result.
- The fingerprint covers source, not compiled caches: `__pycache__/` is ignored by git, and Python runs a `.pyc` whose
  header matches an untouched source in preference to the source. Nothing in a normal run produces such a file.
- An untracked, not-ignored file larger than `MAX_UNTRACKED_BYTES` (20,000,000 bytes) in `identity.py` makes `run`
  exit 1 until it is moved or ignored.
- Dev workspaces share `outputs/`. Experiment names, not workspace names, key results, so two workspaces that write the
  same experiment name overwrite each other.
- The registry is not in git. `WORKSPACES.md.bak` holds the version before the last write, and `check` says what the
  registry and the disk disagree on. A registry that cannot be read is an error that names the file and the backup. The
  registry holds no summary of what a workspace changed: `ls` and the plan of `merge` read it from git when they run.
- The lock on the registry is an `flock`. It excludes processes on one machine, and whether it excludes across machines
  on the shared filesystem is not verified, so do not operate the registry from two machines at once.
- `allows` judges one call against the registry and the disk at that moment. Nothing holds a lock between the call and
  the write it was asked about. It cannot stop two agents both sent to work in one workspace, since each may be allowed
  when asked on its own. It also does not see what a command actually writes: a caller that runs a shell command after
  `allows` said yes gets no check on what that command writes, only on the paths it named to `allows` beforehand.
- `merge` never prepares root for you. Merging a workspace whose parent is root needs root to already be a clean
  checkout on its own branch. An uncommitted change, a mid-rebase state or a detached HEAD there makes `merge` refuse
  until a person fixes root, since the tool will not touch root to make it ready.
- When the child's head is already an ancestor of the parent's head, `merge` trusts that ancestry as proof the merge
  already happened and closes the entry without checking the parent is clean or looking for a conflict. A child merged
  through some other route that leaves its head reachable from the parent, such as a cherry-pick or a rebase onto the
  parent, is accepted on that basis alone. This includes a workspace that has made no commit since its fork: merging it
  closes the record as already merged without creating a commit.
- `run <name>` leaves a marker in `workflow/_shared/workspaces/.runs/` for the duration of the command and removes it
  afterward. It is advice, not a lock: nothing stops a write while a marker exists, it only makes `merge`, `discard`
  and forking a child refuse while one is there. A marker made on this machine stops refusing once its process is gone.
  One made on another machine refuses forever, since its process cannot be checked from here. A `kill -9` leaves the
  marker on disk. `check` reports it as stale, with the command needed to remove it, once its process is gone on this
  host, it cannot be read, or it was made on another machine more than 48 hours ago. A foreign marker younger than that
  still blocks `merge`, `discard` and forking without being reported as stale. `run root` leaves no marker.
- A `kill -9` inside `new`, `merge` or `discard` leaves a partial state. "When a command cannot finish" above says which
  one each command leaves and what clears it.
- Nothing deletes a scratch directory by itself. `/tmp/simrl_analysis/` grows one directory per dev workspace and one for
  root, named after the directory of the main checkout. Closing a workspace with `merge` or `discard` removes only the
  trace directory on the machine that runs the command. A trace directory the same workspace left on another machine is
  untouched and stays until it is removed there.
- A main script that lies in no checkout of the repository is accepted by `identity.launched_identity()`, since only
  `srl` and its engine are checked, so a driver kept outside the repository runs with a full identity. This is by
  design, so that an installed `pytest` works. Nothing checks that `SIMRL_CODE_FINGERPRINT` is the fingerprint of the
  tree when a process sets it by hand instead of through `run`.
- `git gc` prunes a worktree whose directory is missing after three months on its own (`gc.worktreePruneExpire`), which
  would deregister the worktrees of other machines in this shared repository. Configure the repository with `git config
  gc.worktreePruneExpire never`. A person with access to the shared repository has to do that, because the tool never
  runs it and never prunes. Until it is set, `git gc`, which `git gc --auto` also starts after commits, removes the
  registration of any worktree whose directory is missing on the machine running it and is older than three months.
- Reaching `max_live` is solved by closing a workspace with `merge` or `discard`, as the "Closing a workspace" section
  above describes, or by raising `max_live` in the header of `WORKSPACES.md`.

### Environment

A command needs the conda environment as well as a workspace. `SIMRL_ENV_HOME` names the directory that holds
`env/simrl.sh`, one level above the checkout, and the preflights and `validate/scripts/run_sim.py` read it to source the
environment. Export it before the first command. A missing or wrong value is an error, never a fallback.

## Handoffs

```
main ──(change, control, points)──▶ validate ──▶ outputs/simulate/<exp>/summary.json
main ──(summary.json [+ row ids])──▶ analysis ──▶ outputs/analysis/<exp>/<row>/{diagnosis.json, figures/, report.md}
main reads the diagnosis, designs the next change, and goes back to validate
main ──(record)──▶ proposal open ──▶ change ──▶ proposal-reviewer ──▶ validate ──▶ proposal judge ──▶ the person closes it
```

The two units never call each other. Each reads inputs the main session passes as a file path or
row selection, and writes outputs under `outputs/` for the main session to read back. `validate`
never knows `analysis` exists, and `analysis` never re-runs a sweep, it only re-runs rows it is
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
