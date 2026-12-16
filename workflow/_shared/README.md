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
| `scripts/workspace/__main__.py` | The command line only, run as `python workflow/_shared/scripts/workspace <subcommand>`: `new`, `ls`, `check`, `candidates`, `note`, `run`, `merge`, `discard`, `allows`, and the exit code each gives. |
| `scripts/workspace/git.py` | The git worktree mechanics the other modules share: run git, lock a file, list, add and remove worktrees. It decides nothing about which worktree may be removed, and it has no function that runs `git worktree prune`. |
| `scripts/workspace/identity.py` | Code identity. Takes the fingerprint of a working tree, starts a process pinned to a tree, and reports which `srl` a process imported. Run as `python -m workspace.identity` with `workflow/_shared/scripts` on `PYTHONPATH`. |
| `scripts/workspace/registry.py` | The registry file `WORKSPACES.md` of dev workspaces: parse, render and check it. It never runs git. |
| `scripts/workspace/store.py` | Where workspaces live and how the registry is stored: the workspaces directory, the registry lock, `load` and `save`. |
| `scripts/workspace/placement.py` | What a workspace gets from its parent and the main checkout: `copy_ignored` copies the gitignored experiment scripts once, `link_shared` links the shared data. |
| `scripts/workspace/summary.py` | What a workspace changed relative to a commit, computed from git when asked: the commits, the files touched, and the uncommitted changes. Nothing stores it. |
| `scripts/workspace/run.py` | Running a command in a dev workspace or the main checkout where it stands, with the live-run marker of a dev workspace and the fingerprint compare before and after. |
| `scripts/workspace/guard.py` | Why a child cannot be forked from a workspace, why a workspace cannot be merged into its parent, and where an agent working in a directory may write. Read-only: never creates, writes or removes anything. |
| `scripts/workspace/dev.py` | Dev workspaces: make, list, check, find merge or discard candidates, and annotate them. |
| `scripts/workspace/close.py` | Closing a dev workspace: `merge` lands its branch in its parent with a revertable merge commit, `discard` deletes its branch. Both close the registry entry and remove the worktree and the local trace directory. A refusal or a plan without `yes` changes nothing. |
| `workspaces/`, `WORKSPACES.md`, `WORKSPACES.md.bak`, `.workspaces.lock` | Not in git. The workspaces, the registry with its backup, and the lock for writing the registry. Only the workspace modules write them. |

The modules in `scripts/workspace/` import in one direction. `git.py` and `registry.py` import no other module of the
package. `identity.py` imports `git.py` and `registry.py`, `store.py` imports `git.py` and `registry.py`, and `summary.py`
imports `git.py`. `placement.py` imports `git.py` and `identity.py`. `run.py` imports `git.py`, `identity.py`,
`placement.py`, `registry.py` and `store.py`. `guard.py` imports `git.py`, `registry.py`, `run.py` and `store.py`. `dev.py`
imports `git.py`, `guard.py`, `placement.py`, `registry.py`, `run.py`, `store.py` and `summary.py`, and `close.py` imports
`git.py`, `guard.py`, `identity.py`, `registry.py`, `run.py`, `store.py` and `summary.py`. `__main__.py` imports `close.py`,
`dev.py`, `git.py`, `guard.py`, `identity.py`, `registry.py`, `run.py` and `store.py`, and no module imports it.
`workflow/README.md` says what a workspace is and how to run in one.

Every unit's `AGENT.md` tells its agent to read `lessons.md` here as well as its own
`memory/lessons.md`.
