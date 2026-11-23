# Interactive mode

The person takes part in the design and approves each step. This file is read by the session that talks with them.
In it and in `review-half.md`, `proposal` means `python workflow/proposal/scripts/proposal`.

## Before anything else

Confirm the current directory is a dev workspace, not the main checkout: list the workspaces with
`python workflow/_shared/scripts/workspace ls --json` and compare the current directory with the `path` of an entry
whose `kind` is `"dev"` and whose `status` is `"active"`.

If it is not one, propose a workspace, a name, a `--from` source (`root` or a live workspace) and a one-line `--why`,
and ask the person to approve it, reject it, or give another name, source or why. Never create it silently, and never
hand the command back for them to type: creating it is this mode's own first step, gated on their answer. Once they
approve, run `python workflow/_shared/scripts/workspace new <name> --from <source> --why "<why>"` yourself. If they
reject it or propose something else, follow what they say.

## The method

Always these phases, in this order. Invoke each skill through the `Skill` tool exactly as it specifies. This file does
not restate how brainstorming asks its questions, how writing-plans sizes a task, or how subagent-driven-development
runs its reviews.

1. `superpowers:brainstorming` on the idea. Its output is a design at
   `docs/superpowers/specs/<date>-<topic>-design.md`.
2. Write the record from the approved design, as `reference/record.md` says, with `mode` `interactive` and the spec's
   path as `source.spec`, show it to the person, and run `proposal open --record <file>`. Do this before any code
   exists: `open` takes the test baseline from the workspace as it stands.
3. `superpowers:writing-plans` on the approved design. Its output is a plan at
   `docs/superpowers/plans/<date>-<topic>.md`.
4. `superpowers:subagent-driven-development` on the approved plan. Its output is the implemented, tested, committed
   change.
5. `review-half.md`, from `proposal check` to how the round closes.

## What this mode fixes on top of the skills

1. **Never open a second workspace.** You are inside one. Specs, plans and commits all belong in it.
2. **Specs and plans land in this workspace.** `docs/superpowers/specs/` and `docs/superpowers/plans/` resolve
   relative to the current directory, which is the workspace, so no path override is needed.
3. **Skip `superpowers:using-git-worktrees`.** The implementation phase opens no nested worktree. Tell every
   implementer and reviewer subagent of `subagent-driven-development` to work directly inside this workspace's path.
4. **Every command that touches `srl/` runs through the workspace runner:**
   `python workflow/_shared/scripts/workspace run <this-workspace> -- <command>`, never a bare invocation.
5. **Collapse brainstorming's written-spec review into the same approval.** When the design's sections were approved
   one by one in the conversation, not by a single early "sounds good", the written spec is that approval written
   down, not a new decision. Do not ask the person to read it again from disk. Go on to the record once the spec's
   self-review passes. If the self-review finds something that changes what was approved, not only its wording, stop
   and show that change: it is a new decision.
6. **The record is the contract with the review half.** Its prediction names the arms `validate` must use and its
   points are the points it runs. If the design changes after `open`, amend the record with the person
   (`proposal amend <id> <field> --value <json> --by person`), and know that `judge` will name an amended prediction.
7. **When the round ends**, merged, discarded, kept or stopped partway, append what happened to `memory/lessons.md`,
   following the rules at that file's header.
