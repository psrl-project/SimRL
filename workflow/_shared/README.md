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
| `scripts/codepin.py` | Pins a run to a commit of the working tree, builds a clean tree for it, and reports which `srl` a process imported. |
| `scripts/gitwt.py` | The git worktree mechanics `codepin.py` and the worktree registry share: run git, lock a file, list, add and remove worktrees. It decides nothing about which worktree may be removed, and it has no function that runs `git worktree prune`. |

Every unit's `AGENT.md` tells its agent to read `lessons.md` here as well as its own
`memory/lessons.md`.
