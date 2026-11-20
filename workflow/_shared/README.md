# Shared

Files that every workflow unit reads and none of them owns. This folder is not a unit. It has no
`SKILL.md` or `AGENT.md`, so the "Adding a unit" checklist in `workflow/README.md` does not apply
and no pointer is needed under `.claude/`.

| File | What it is |
|---|---|
| `lessons.md` | Gotchas any unit would otherwise rediscover. The criterion for what belongs here is at the top of the file. |
| `PERMISSIONS.md` | Which paths each unit may create, append to, insert into, or must never touch. |
| `permissions.json` | The same rules in a form `scripts/tier_check.py` reads. It is the source of truth and `PERMISSIONS.md` cites it. |
| `scripts/tier_check.py` | Classifies what a unit changed since a snapshot of the working tree. |
| `scripts/pin.py` | Code identity. Snapshots a working tree into a commit, starts a process pinned to a tree, and reports which `srl` a process imported. |
| `scripts/registry.py` | The registry file `WORKSPACES.md` of dev workspaces: parse, render and check it. It never runs git. |
| `scripts/workspace.py` | The command line only: `new`, `ls`, `check`, `candidates`, `note`, `refresh`, `run`, `merge`, `discard`, `allows`, `gc`, and the exit code each gives. |
| `scripts/workspace_store.py` | Where workspaces live and how the registry is stored: the workspaces directory, the registry lock, `load` and `save`. |
| `scripts/workspace_placement.py` | What a workspace gets from the main checkout: `carry` copies the ignored scripts, `link_shared` links the shared data. |
| `scripts/workspace_summary.py` | What a workspace changed relative to a commit, computed from git: the commits, the files touched, and the uncommitted changes. Renders the auto block of a registry entry. |
| `scripts/workspace_replay.py` | Replay workspaces: detached checkouts of past commits, built on demand and removed by age. |
| `scripts/workspace_run.py` | Running a command pinned to a dev workspace, the main checkout or a commit, with the live-run marker of a dev workspace and the check that the workspace held still. |
| `scripts/workspace_guard.py` | Why a child cannot be forked from a workspace, why a workspace cannot be merged into its parent, and where an agent working in a directory may write. Read-only: never creates, writes or removes anything. |
| `scripts/workspace_close.py` | Closing a dev workspace: `merge` lands its branch in its parent with a revertable merge commit, `discard` deletes its branch. Both close the registry entry and remove the worktree and the local trace directory. A refusal or a plan without `yes` changes nothing. |
| `scripts/workspace_dev.py` | Dev workspaces: make, list, check, find merge or discard candidates, and annotate them. |
| `scripts/gitwt.py` | The git worktree mechanics `pin.py` and the workspace modules share: run git, lock a file, list, add and remove worktrees. It decides nothing about which worktree may be removed, and it has no function that runs `git worktree prune`. |
| `workspaces/`, `WORKSPACES.md`, `WORKSPACES.md.bak`, `.workspaces.lock` | Not in git. The workspaces, the registry with its backup, and the lock for writing the registry. Only the workspace modules write them. |

The workspace modules import in one direction: `workspace_store.py`, which imports `gitwt.py` and `registry.py`,
`workspace_placement.py`, which imports `gitwt.py` and `pin.py`, and `workspace_summary.py`, which imports only
`gitwt.py`, then `workspace_replay.py`, then `workspace_run.py`, then `workspace_guard.py`, then `workspace_close.py`
and `workspace_dev.py`, and `workspace.py` last. No module imports `workspace.py`. `workflow/README.md` says what a
workspace is and how to run in one.

Every unit's `AGENT.md` tells its agent to read `lessons.md` here as well as its own
`memory/lessons.md`.
