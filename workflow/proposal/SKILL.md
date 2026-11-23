---
name: proposal
description: Use when turning a confirmed idea for a new scheduling, routing or admission strategy, or any other change to srl/, into a tested, committed change. Interactive only: read by a human-led session, never dispatched as an unsupervised subagent, because its first phase needs a real conversation with a person.
---

# Propose a change to srl/

Turns an idea into a tested, committed change in `srl/`, inside a dev workspace that already exists.
This file is read by the session doing the work, not dispatched as a Task subagent: the first phase
below needs a real back-and-forth with a person, which an unsupervised subagent cannot hold.

This is the **interactive** mode. A **non-interactive** mode, for driving a proposal without a human
present, is a separate unit that does not exist yet. Never improvise a non-interactive proposal from
this file; wait for that unit instead.

## Before anything else

Confirm the current directory is a dev workspace, not the main checkout. List the workspaces with
`python workflow/_shared/scripts/workspace ls --json` and check the current directory against the
`path` of an entry whose `kind` is `"dev"` and whose `status` is `"active"`. If it is not one, stop
and ask the person to run `python workflow/_shared/scripts/workspace new <name>` first. Never run
`workspace new` yourself: this unit always works inside a workspace someone else opened.

## The method

Always these four phases, in this order, each invoked through the `Skill` tool exactly as that skill
specifies. This file does not restate how brainstorming asks its questions, how writing-plans
right-sizes a task, or how subagent-driven-development runs its review loop: read each skill when you
reach it.

1. `superpowers:brainstorming` on the idea. Its output is a design at
   `docs/superpowers/specs/<date>-<topic>-design.md`.
2. `superpowers:writing-plans` on the approved design. Its output is a plan at
   `docs/superpowers/plans/<date>-<topic>.md`.
3. `superpowers:subagent-driven-development` on the approved plan. Its output is the implemented,
   tested, committed change.
4. Hand the change to `validate` (to measure it against a baseline) or `analysis` (to explain a
   result), the same way either is used for anything else. Neither needs anything new from this unit.

## What this unit fixes on top of the four skills

1. **Never open a second workspace.** You are already inside one (checked above). Specs, plans and
   commits all belong in it.
2. **Specs and plans land in this workspace automatically.** `docs/superpowers/specs/` and
   `docs/superpowers/plans/` resolve relative to the current directory, which is already the
   workspace, so no path override is needed.
3. **Skip `superpowers:using-git-worktrees`.** Do not let the implementation phase open a nested
   worktree of its own. When dispatching an implementer or reviewer subagent from
   `subagent-driven-development`, tell it to do its work directly inside this workspace's path.
4. **Every command that touches `srl/` runs through the workspace runner:**
   `python workflow/_shared/scripts/workspace run <this-workspace> -- <command>`, never a bare
   invocation.
5. **When you finish** — merged, abandoned, or stopped partway — append what happened to
   `memory/lessons.md`, following the rules at that file's own header.
