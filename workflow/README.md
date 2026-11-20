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
- Paths come from the repository root (derived from the file location) or from `SIMRL_ENV_HOME`,
  the directory that holds `env/` next to the checkout. Never write an absolute path. A missing
  variable is an error, not a fallback.

## Code identity

A result has to name the code that produced it, and a commit alone does not guarantee that. Three facts get in the way.
The conda environment's editable install maps `srl` to one fixed directory, so where a script is started does not
decide which `srl` it imports: that directory wins unless `PYTHONPATH`, `python -m` or `python -c` from the repository
root, or `pytest` under this repository's `pythonpath` setting overrides it. A run reads code off disk for hours, so an
edit in the middle changes the model under it. And the experiment drivers are gitignored, so no commit holds them. A run
therefore needs a directory that holds exactly one state of the code, drivers included. That directory is a workspace:
a git worktree with the code at one commit, the gitignored scripts a run needs, and links to the shared data.

Every command that imports `srl` starts through `python workflow/_shared/scripts/workspace.py run`, in one of the three
forms below. `run` prints `workspace: running on <commit>` to stderr, then starts the command with the workspace as
its working directory and first on `PYTHONPATH`, `SIMRL_CODE_COMMIT` set to the commit and `SIMRL_CODE_ROOT` set to the
workspace. `--root <checkout>` before the subcommand names any checkout of the repository. Workspaces always live in
its main checkout.

### The three ways to run

| Command | Runs in | Pinned to |
|---|---|---|
| `workspace.py run root -- <command>` | the replay workspace of a snapshot of the main checkout | that snapshot |
| `workspace.py run <name> -- <command>` | the dev workspace `<name>`, where it stands | a snapshot of it taken before the command |
| `workspace.py run --commit <sha> -- <command>` | the replay workspace of `<sha>` | `<sha>` |

Give exactly one of `root`, a name and `--commit`. A replay workspace is a detached checkout of one commit at
`workflow/_shared/workspaces/replay/<sha12>`, built the first time and reused after. Each use links the shared data
into it again and refreshes its scratch plugins (`experiments/{probes,readers,figures}/`) from the main checkout, so a
plugin written after a row was recorded still attaches to a replay of it. That copy adds new plugins and updates
changed ones and never deletes, so a plugin removed from the main checkout stays in a replay workspace that already
holds it. The experiment drivers (`workflow/validate/experiments/*.py`, `workflow/analysis/experiments/*.py`) come
from the commit alone and are never refreshed this way, because a result row records that commit and the workspace
must hold exactly its drivers. A driver of the main checkout that is not in the commit is therefore unavailable in
that commit's replay. Run a newer driver with `run root`, whose snapshot holds whatever the main checkout currently
has. `ensure_replay` refuses a workspace whose drivers differ from the commit, naming up to five of the paths and the
`git worktree remove --force` command that clears it, never `git worktree prune`, after which the next call rebuilds
it clean from the commit. Make sure no run is using it first: a replay workspace carries no run marker.
The main checkout cannot be held still while a command reads it, so `run root` always takes a snapshot first and runs
the copy.

`python workflow/_shared/scripts/pin.py snap` takes that snapshot on its own and prints the commit. It commits the
working tree: tracked files, untracked files that are not ignored, and the gitignored drivers
`workflow/validate/experiments/*.py` and `workflow/analysis/experiments/*.py`. The commit has HEAD as its parent and a
fixed author and date, so equal content gives an equal commit, and it is kept under `refs/simrl/code/<sha>`, which lets
a row be replayed after its workspace is gone. The scratch plugins under `experiments/{probes,readers,figures}/` are
not in it, so writing a probe does not change the code identity.

Snap after the change in `srl/` and the experiment script are written, since the commit holds neither before that, and
snap again only when you mean to change the code: an edit to either after the snap needs a new snap and a rerun of every
arm. Two commands of one comparison that each take their own snapshot, as `run root` does, get two commits as soon as
anything in the checkout changed between them, such as a draft, a lessons file or another session's work, and gate G5
then fails after the compute is spent. So take the commit once with `pin.py snap` and start every command of the
comparison as `workspace.py run --commit <that commit> -- <command>`. `run root` is for a single one-off command.

The working directory of the command is the workspace. Results go under `outputs/`, which is linked to the main
checkout's `outputs/`, or to an absolute path outside the workspace. Use paths relative to the workspace for scripts
and for `simulate.sh`, never an absolute path into your own checkout. Hydra `--multirun` writes `multirun/` into the
working directory, so pass `hydra.sweep.dir=outputs/<name>`.

After the command, every run checks that the workspace held still. A dev run compares two snapshots taken before
and after the command, which hold the tracked files, the untracked files git does not ignore, and the drivers
`workflow/validate/experiments/*.py` and `workflow/analysis/experiments/*.py`. An edited probe, reader or figure, an
edit made and reverted inside one run, and any other file git ignores are not seen by that compare, a regular file
written where the `outputs` link should be included, since that path stays ignored whatever is on disk at it.
A replay run (`run root`, `run --commit`) asks git what is untracked or modified beyond what `carry` and
`link_shared` place, and separately compares the drivers in the workspace against the commit. A driver written or
edited in a replay workspace is reported this way, while a file git ignores for another reason, the `outputs` link
swapped for a regular file included, is not. When the workspace changed, `run` names up to five of the changed paths
on stderr and exits 70 whatever the command returned, because the results are not tied to the commit it announced. A
renamed file is listed under both names. Exit 70 means the workspace changed during the run, and a command that
itself exits 70 cannot be told apart from it.

A process that calls `pin.launched_identity()` refuses when `srl`, its engine, `pin.py` or `gitwt.py` come from outside
the workspace, or when its main script lies in another checkout of the repository, so an installed `pytest` is fine. A
process that writes a manifest refuses when `srl` does. A `validate` driver calls `launched_identity()` itself, as
`smoke.py` does, because `replayspec.attach` only requires the identity it returns. A plain script that does none of
this is not stopped, so always use paths relative to the workspace. A `validate` row records `code` (the `commit`), a
run bundle's manifest records the same, and a replay or zoom refuses a row or bundle recorded on a commit other than the
one the process is pinned to. The commits live in the shared repository, so a row can be replayed from any machine that
mounts this checkout. The `code` of a converted real run (`verl` or `psrl`) names the commit of the process that
converted it, not of the run, and nothing checks it.

### Dev workspaces

A dev workspace has its own branch and a registry entry, and stays until a person agrees to remove it. The commands:

- `workspace.py new <name> --from <root|parent> --why "<one line>"` makes `workflow/_shared/workspaces/<name>` on a new
  branch `ws/<name>` at the head of its parent, registers it in `WORKSPACES.md` and prints its path. The name is
  lowercase letters, digits and hyphens starting with a letter or digit, is not `root` or `replay`, is not exactly 12
  hex digits (`[0-9a-f]{12}` names the replay workspace of a commit), and is never reused,
  closed workspaces included. A parent that is a workspace must be on its own branch, hold no uncommitted changes and
  sit where `new` froze it. From root, `new` warns when the main checkout holds uncommitted paths, which the new
  workspace does not get. At most `max_live` workspaces are live, 8 unless the header of `WORKSPACES.md` says
  otherwise.
- `workspace.py ls [--json]` lists root, the registered workspaces with their parent, status, whether they are clean,
  how many commits they are ahead and how long they have been idle, and the replay workspaces. With `--json`, every
  dev workspace's row also holds `notes` (every note, oldest first); an active workspace's row additionally holds
  `summary` (what `workspace_summary.summary` returns), `can_fork` and `can_merge` (each `{"ok", "reasons"}`, the
  cheap checks `workspace_guard` runs), and `already_in_parent` (whether its head already sits in its parent's head).
- `workspace.py check` compares the registry with git and the disk, repairs nothing, and exits 1 when it found a
  problem. Each problem is a sentence. A worktree or a branch that no registry entry owns comes with the commands that
  clear it. It also counts the other worktrees of the repository, which it never touches.
- `workspace.py candidates [--json]` lists the active leaves that can be merged or discarded, most idle first.
- `workspace.py note <name> "<text>"` appends a stamped line to what the workspace changed relative to its parent.
- The block under `<!-- auto -->` in a registry entry holds, read fresh from git, how many commits the workspace has
  made since its fork point, each one's short sha and subject, the files those commits touched, and any uncommitted
  change in the workspace. A person reads it in `WORKSPACES.md`. No program parses it. It is recomputed, for a
  workspace that is active and whose directory is a worktree, by `note`, by a `run` in that workspace, and by
  `refresh`.
- `workspace.py refresh [name]` recomputes the auto block of one active workspace, or of every active one when `name`
  is left out.
- `workspace.py merge <name> [--yes]` merges the live dev workspace `name` into its direct parent with a merge commit
  or prints the plan without `--yes`. With `--yes`, the order is: the merge itself (skipped when the child's head is
  already an ancestor of the parent's head, either because it has made no commit since the fork or because it reached
  the parent some other way, such as a merge made outside the tool), one registry write that closes the entry and
  updates the parent's freeze and auto block, then the removal of the child's worktree, its branch, and its local
  trace directory. A refusal or a found conflict changes nothing.
- `workspace.py discard <name> [--yes]` discards the live dev workspace `name`, or prints the plan without `--yes`.
  With `--yes`, the order is: the sha the branch points at, a durable marker recording that sha, the removal of the
  worktree and of the branch, the removal of the local trace directory, then one registry write that closes the entry
  and updates the parent's freeze, after which the marker is cleared. A refusal changes nothing. No `refs/simrl/*` ref
  is ever touched, so a row recorded on a snapshot of this workspace stays replayable.
- `workspace.py allows --cwd <dir> <path> [path ...]` says whether an agent working in `dir` may write the paths.
  Returns 0 when it may, 2 otherwise. `dir` in root or in a replay workspace always returns 2, since neither is a
  place an agent writes. Only a path inside the active dev workspace that `dir` is in can return 0.
- `workspace.py gc --older-than-days N` removes the replay workspaces not run for N days and prints their paths. It
  never touches a dev workspace and never removes a commit's ref.

A dev workspace holds its branch `ws/<name>`, the gitignored scripts of its parent copied when `new` made it
(`workflow/validate/experiments/*.py`, `workflow/analysis/experiments/*.py` and the `probes/`, `readers/` and
`figures/` scripts under the latter), and links to the main checkout's `outputs/`, `third_party/*` and
`examples/workload/*.jsonl`. `run <name>` runs the command in it where it stands. Scratch plugins are read from
`workflow/analysis/experiments/` of the workspace the command runs in, so a plugin for a dev workspace is written in
that workspace.

### Closing a workspace

`merge` and `discard` are the way a dev workspace ends. Always after the user agrees: run the command without `--yes`
first, show the plan, and only run it again with `--yes` once the user agreed to that plan.

`merge <name> [--yes]` merges a leaf into its direct parent with a merge commit a person can revert with one command.
It refuses when the workspace is not a leaf, its directory is missing, another branch is checked out, it holds an
uncommitted change, a command is running in it, or the parent cannot take the merge (root needs a clean checkout with
a branch, a workspace parent needs the same plus its frozen head and no command running in it). A merge that would
conflict is refused with the git command needed to resolve it in a separate session. When the child's head is already
an ancestor of the parent's head, nothing is merged and the entry is closed as already merged. Either way, closing
removes the worktree, the branch, and the workspace's local trace directory under `/tmp/simrl_analysis/`.

`discard <name> [--yes]` throws a leaf away. It asks less than `merge`: the workspace may hold any uncommitted
change and need not be on its own branch, but it must still be a leaf with no command running in it. The plan names
every commit that exists only on the workspace's branch and says, commit by commit, whether a `refs/simrl/code/`
snapshot keeps it reachable after the branch is gone. Discarding removes the worktree, the branch, and the local
trace directory, and closes the entry. No `refs/simrl/*` ref is ever touched, so a row recorded on a snapshot of the
workspace stays replayable regardless.

A replay workspace that holds a change is skipped by `gc` until it is removed. After the user agrees, or after you
checked that it holds nothing you need, remove it with `git worktree remove --force <path>`. Make sure no run is using
it first: a replay workspace carries no run marker.

#### When a command cannot finish

A `kill -9` can still leave a worktree and a branch that no registry entry owns: between `new` creating them and
saving the registry entry, or between `merge` or `discard` closing the entry and removing them. `check` names each
such worktree and branch under "not registered" and prints the exact commands that clear them: `git worktree remove
--force --force <path>`, then `git branch -D <branch>`. Never run `git worktree prune` instead, which deregisters
every worktree whose directory is missing on the machine running it, including those of other machines. Run `merge`
or `discard` again first when the registry still shows the workspace as active. The commands above are for what is
left once it does not.

### Exit codes

`workspace.py` exits 0 on success and 2 on a usage error. `new` exits 3 when the limit of live workspaces is reached.
`check` exits 1 when it found a problem. `merge` and `discard` exit 1 when refused, a conflicting `merge` included.
`allows` is the one command that does not exit 1 on failure: it exits 2 on a refusal and on any error that stops it
from deciding, so nothing that is not a clean yes reads as 0. Every other command exits 1 when a workspace, the
registry or git fails, which includes naming both or neither of a workspace and `--commit` to `run`. `run` also
exits with:

- the exit code of the command, or `128 + n` when the command died of signal `n`;
- 70 when the workspace changed during the run;
- 127 when the command is not found and 126 when it cannot be executed;
- 1 when a step after the command ran fails, such as recording the run or taking the second snapshot, and the message
  then says what the command returned.

### Limits

- The check after a run detects an edit made during the run and does not prevent it. It applies to every run, dev,
  root and commit. It does not see an edit that was made and reverted inside one run, a file git ignores other than
  the drivers, or a regular file written where a linked path (`outputs`, `third_party/*`,
  `examples/workload/*.jsonl`) should be, since that path stays ignored whatever is on disk at it. The same holds
  across two runs that use one replay workspace at once: a file written and reverted by one run inside the window of the
  other is not seen by either.
- The identity covers the source in the workspace, not compiled caches: `__pycache__/` is ignored by git and by both
  held-still checks, and Python runs a `.pyc` whose header matches an untouched source in preference to the source.
  Nothing in a normal run produces such a file, and a replay workspace that is rebuilt loses its `__pycache__`.
- A replay workspace that a command left changed makes the next `run` of that commit stop with exit 1, naming the
  files, and `gc` skips it until it is removed. Make sure no run is using it first: a replay workspace carries
  no run marker. A file git ignores (`*.jsonl`, `*.png`, `*.log`, `logs/`)
  written into a replay workspace is not reported, and `gc` deletes it together with the workspace. `gc` never touches
  a dev workspace. Results belong under `outputs/` or at an absolute path outside the workspace.
- Dev workspaces share `outputs/`. Experiment names, not workspace names, key results, so two workspaces that write the
  same experiment name overwrite each other.
- `gc` protects a replay workspace a command is running in only by the age of its `.used-` marker, so N must exceed the
  longest run, and `--older-than-days 0` is unsafe while anything runs. `gc` stops at the first workspace it cannot
  remove and names it.
- The registry is not in git. `WORKSPACES.md.bak` holds the version before the last write, and `check` says what the
  registry and the disk disagree on. A registry that cannot be read is an error that names the file and the backup.
- The lock on the registry and the per-commit lock of a replay workspace are `flock`s. They exclude processes on one
  machine, and whether they exclude across machines on the shared filesystem is not verified, so do not operate the
  registry, or build the same replay workspace, from two machines at once.
- A `kill -9` between creating a worktree and saving the registry entry leaves a worktree and a branch that no entry
  owns. `new` refuses the same name until they are cleared, and `check` names both with the commands that clear them,
  the same commands as in When a command cannot finish. No registry entry exists to close.
- A driver that is a symlink is snapshotted as a symlink and so points outside the workspace. When it calls
  `launched_identity()`, the guard refuses it only if the link points into another checkout of the repository. A link
  to anywhere else is not stopped, and the run's code is then outside the commit.
- `allows` judges one call against the registry and the disk at that moment. Nothing holds a lock between the call
  and the write it was asked about. It cannot stop two agents both sent to work in one workspace, since each may be
  allowed when asked on its own. It also does not see what a command actually writes: a caller that runs a shell
  command after `allows` said yes gets no check on what that command writes, only on the paths it named to `allows`
  beforehand.
- `merge` never prepares root for you. Merging a workspace whose parent is root needs root to already be a clean
  checkout on its own branch. An uncommitted change, a mid-rebase state or a detached HEAD there makes `merge` refuse
  until a person fixes root, since the tool will not touch root to make it ready.
- When the child's head is already an ancestor of the parent's head, `merge` trusts that ancestry as proof the
  merge already happened and closes the entry without checking the parent is clean or looking for a conflict. A
  child merged through some other route that leaves its head reachable from the parent, such as a cherry-pick or a
  rebase onto the parent, is accepted on that basis alone. This includes a workspace that has made no commit since
  its fork: merging it closes the record as already merged without creating a commit, the same as for one merged by
  another route.
- `run <name>` leaves a marker in `workflow/_shared/workspaces/.runs/` for the duration of the command and removes
  it afterward. It is advice, not a lock: nothing stops a write while a marker exists, it only makes `merge`,
  `discard` and forking a child refuse while one is there. A marker made on this machine stops refusing once its
  process is gone. One made on another machine refuses forever, since its process cannot be checked from here. A
  `kill -9` leaves the marker on disk. `check` reports it as stale, with the command needed to remove it, once its
  process is gone on this host, it cannot be read, or it was made on another machine more than 48 hours ago. A
  foreign marker younger than that still blocks `merge`, `discard` and forking without being reported as stale.
- Nothing deletes a scratch directory. `/tmp/simrl_analysis/` grows one directory per dev workspace and one per
  replayed commit, including a commit whose replay workspace `gc` has already removed. Closing a workspace with
  `merge` or `discard` removes only the trace directory on the machine that runs the command. A trace directory the
  same workspace left on another machine is untouched and stays until it is removed there.
- A snapshot refuses an untracked, not-ignored file larger than `MAX_UNTRACKED_BYTES` (20,000,000 bytes) in
  `pin.py`. `pin.py snap`, `run root` and `run <name>` exit 1 until it is moved or ignored. `run --commit` takes no
  snapshot and is unaffected.
- A main script that lies in no checkout of the repository is accepted by `pin.launched_identity()`'s guard, so a
  driver kept outside the repository runs with a full identity. This is by design, so that an installed `pytest`
  works. Nothing checks that `SIMRL_CODE_COMMIT` names a real commit or matches the tree when a process sets it by
  hand instead of through `launch`.
- `git gc` prunes a worktree whose directory is missing after three months on its own (`gc.worktreePruneExpire`),
  which would deregister the worktrees of other machines in this shared repository. Configure the repository with
  `git config gc.worktreePruneExpire never`. A person with access to the shared repository has to do that, because the
  tool never runs it and never prunes. Until it is set, `git gc`, which `git gc --auto` also starts after commits,
  removes the registration of any worktree whose directory is missing on the machine running it and is older than
  three months.
- Reaching `max_live` is solved by closing a workspace with `merge` or `discard`, as the "Closing a workspace"
  section above describes, or by raising `max_live` in the header of `WORKSPACES.md`.

### Environment

A command needs the conda environment as well as a workspace. `SIMRL_ENV_HOME` names the directory that holds
`env/simrl.sh`, one level above the checkout, and the preflights and `validate/scripts/run_sim.py` read it to source the
environment. Export it before the first command. A missing or wrong value is an error, never a fallback.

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
