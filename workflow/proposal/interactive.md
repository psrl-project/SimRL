# Interactive mode

The person takes part in the design and approves each step. This file is read by the session that talks with them.

Two conventions hold in this file and in `review-half.md`. `<root>` is the absolute path of the main checkout, the
`path` of the entry whose `kind` is `"root"` in `python workflow/_shared/scripts/workspace ls --json`. Every `proposal`
command is written out in full, `python <root>/workflow/proposal/scripts/proposal --root <root> <command>`, and every
`tier_check.py` command carries the `<root>/` prefix, so each works from any directory and whatever the workspace's own
copy of `workflow/` holds. The prose "non-interactive" is the record value `noninteractive`.

## Before anything else

Confirm the current directory is a dev workspace, not the main checkout: list the workspaces with
`python workflow/_shared/scripts/workspace ls --json` and compare the current directory with the `path` of an entry
whose `kind` is `"dev"` and whose `status` is `"active"`.

If it is not one, propose a workspace, a name, a `--from` source (`root` or a live workspace) and a one-line `--why`,
and ask the person to approve it, reject it, or give another name, source or why. Never create it silently, and never
hand the command back for them to type: creating it is this mode's own first step, gated on their answer. Once they
approve, run `python <root>/workflow/_shared/scripts/workspace new <name> --from <source> --why "<why>"` yourself.
If they reject it or propose something else, follow what they say.

The path `workspace new` prints is the workspace, and from then on you work there. A Bash call does not keep its
working directory, so every later command starts with `cd <workspace> && ...` or uses absolute paths. A relative
`workflow/...` path would run the workspace's own copy, which an older fork may lack, so once `<root>` is known the
`workspace` command is `<root>/workflow/_shared/scripts/workspace`. This holds for every step below.

## The method

Always these phases, in this order. Invoke each skill through the `Skill` tool exactly as it specifies. This file does
not restate how brainstorming asks its questions, how writing-plans sizes a task, or how subagent-driven-development
runs its reviews.

1. `superpowers:brainstorming` on the idea. Its output is a design at
   `docs/superpowers/specs/<date>-<topic>-design.md`. Leave the approved spec uncommitted in the workspace:
   `docs/superpowers/` is ignored by git, so it never blocks `open` or `check`, and `close` copies it into the ledger.
   Never force it into git with `git add -f`.
2. Write the record from the approved design, as `reference/record.md` says, with `mode` `interactive` and the spec's
   path relative to the workspace as `source.spec`. Keep the record file outside the workspace, for example
   `/tmp/<workspace>-record.json`, show it to the person, and run
   `python <root>/workflow/proposal/scripts/proposal --root <root> open --record <file>`. It prints the round id,
   `<workspace>/<n>`, which every later command takes as `<id>`. Do this before any code exists: `open` takes the test
   baseline from the workspace as it stands.
3. `superpowers:writing-plans` on the approved design. Its output is a plan at
   `docs/superpowers/plans/<date>-<topic>.md`. Leave it uncommitted too, for the same reason: `close` copies the spec
   and the plan into the ledger.
4. `superpowers:subagent-driven-development` on the approved plan. Its output is the implemented, tested, committed
   change.
5. `review-half.md`, from `check` to how the round closes.

## What this mode fixes on top of the skills

1. **Never open a second workspace.** You are inside one. Specs, plans and commits all belong in it.
2. **Specs and plans land in this workspace.** `docs/superpowers/specs/` and `docs/superpowers/plans/` resolve
   relative to the current directory, which is the workspace once you work from there, as stated above, so no path
   override is needed.
3. **Skip `superpowers:using-git-worktrees`.** The implementation phase opens no nested worktree. Tell every
   implementer and reviewer subagent of `subagent-driven-development` to work directly inside this workspace's path.
4. **Every command that touches `srl/` runs through the workspace runner:**
   `python <root>/workflow/_shared/scripts/workspace run <this-workspace> -- <command>`, never a bare invocation.
5. **Collapse brainstorming's written-spec review into the same approval.** When the design's sections were approved
   one by one in the conversation, not by a single early "sounds good", the written spec is that approval written
   down, not a new decision. Do not ask the person to read it again from disk. Go on to the record once the spec's
   self-review passes. If the self-review finds something that changes what was approved, not only its wording, stop
   and show that change: it is a new decision.
6. **The record is the contract with the review half.** Its prediction names the arms `validate` must use and its
   points are the points it runs. If the design changes after `open`, amend the record with the person
   (`python <root>/workflow/proposal/scripts/proposal --root <root> amend <id> <field> --value <json> --by person`),
   and know that `judge` will name an amended prediction.
7. **When the round ends**, merged, discarded, kept or stopped partway, append what happened to
   `<root>/workflow/proposal/memory/lessons.md` with `>>` after `close`, following the rules at that file's header.
