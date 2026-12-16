# Non-interactive mode

A person agrees the record, a subagent implements it unattended, and the review half runs as it does for any round.
The person is present at the two ends and not in the middle. This file is read by the session that talks with them.

The conventions of `interactive.md` hold here too. `<root>` is the absolute path of the main checkout. Every `proposal`
command is written out in full, `python <root>/workflow/proposal/scripts/proposal --root <root> <command>`, and every
`tier_check.py` command carries the `<root>/` prefix, so each works from any directory and whatever the workspace's own
copy of `workflow/` holds.

## 1. Choose the workspace with the person

List the workspaces with `python <root>/workflow/_shared/scripts/workspace ls --json` and show the person what each
one is for, from its `why` and its `notes`, not just its name. They choose one, or ask for a new one. It must be a
leaf that no live child has frozen, because the write guard refuses every write in a workspace that is frozen or has a
command running in it. `open` refuses one that is not active or not clean. Creating one is the same gated step as in
`interactive.md`: propose a name, a `--from` source and a one-line `--why`, and run
`python <root>/workflow/_shared/scripts/workspace new <name> --from <source> --why "<why>"` only after they approve.

## 2. Agree the record, budget included

Read the ledger first: `python <root>/workflow/proposal/scripts/proposal --root <root> ls` shows every round and what
it changed, which is where the record's `prior` comes from. Write the record as
`<root>/workflow/proposal/reference/record.md` describes, with `mode` set to `noninteractive` and a `budget` of
`dev_runs` and `wall_hours`. Keep the file outside the workspace, for example `/tmp/<workspace>-record.json`, because
`open` refuses a workspace with any uncommitted change. Show it to the person and agree it before opening.

The budget is the only thing that stops an unattended agent spending all night. Set `dev_runs` to what the change
honestly needs to check its own wiring, not to what a sweep would want, and `wall_hours` to when you would rather be
told it is stuck.

## 3. Open the round

`python <root>/workflow/proposal/scripts/proposal --root <root> open --record <file>` prints the round id. It also
writes the pointer that the subagent's write guard reads, and only one non-interactive round may be open at a time.

## 4. Dispatch the subagent

Take a snapshot first, so a write the hooks cannot see is still caught. This directory is the dispatch's own, apart
from the reviewer's in `review-half.md`, so the two baselines never mix, and it is retaken for every dispatch:
`python <root>/workflow/_shared/scripts/tier_check.py snapshot --state-dir /tmp/simrl_tier/<workspace>-<n>-dev`.

Dispatch the `proposal` agent with `model: "sonnet"`, and give it in the prompt: the round id, `<root>`, the
workspace's name and its absolute path, and the path of the record file. On a second dispatch after a `revise`, also
give it the reviewer's `review.json`. Nothing else: it reads the rest itself.

When it returns, check what it did outside the workspace with the same `tier_check.py`, `check` instead of
`snapshot`, and `--unit proposal`:
`python <root>/workflow/_shared/scripts/tier_check.py check --unit proposal --state-dir <the same directory>`.
Read its `blocking` list rather than the exit code alone, because the main checkout is shared and another session's
change to it may appear there. Only treat as the agent's own what it could have written.

Its return says `DONE`, `ABANDONED <reason>` or `BLOCKED <reason>`.

- `DONE`: go to step 5.
- `ABANDONED`: show the person the reason and ask how to close the round, as step 7 of `review-half.md` describes.
  Nothing is lost: the patch and the record stay in the ledger.
- `BLOCKED`: show the person what it is stuck on. If they resolve it, dispatch again with the same prompt plus what
  they said.

## 5. Run the review half

`python <root>/workflow/proposal/scripts/proposal --root <root> check <id>` yourself, then follow
`review-half.md` from its step 2. A `revise` verdict, a failing contract check, or a `check` that fails right after
`DONE` sends the round back to step 4 of this file, with the reviewer's `review.json` added to the prompt when there
is one. Before you re-dispatch, read `python <root>/workflow/proposal/scripts/proposal --root <root> status <id>` and
the record's remaining `budget`: a revise round is measured from the verdict that sent it back, but the runs already
taken still count, and `budget` is the person's to amend.

## What this mode fixes on top of the subagent's own instructions

1. **One non-interactive round at a time.** `open` refuses a second one while any non-interactive round is not closed,
   because the write guard names exactly one workspace. Finish or close the first.
2. **The person sets the budget, not the agent.** The agent may amend only `scope`, `risks` and `complexity`, so it
   can neither widen its budget nor move its prediction.
3. **You run `check`, it runs `check --dry-run`.** Its own verification is advisory. The `implemented` event is yours
   to append.
4. **Never dispatch the subagent without an open round.** Its guards refuse every write when the pointer names no
   round being implemented, so it would fail immediately and waste the dispatch.
5. **The guards are not a sandbox.** They stop the obvious accidents and the commands that belong to you. They cannot
   stop Bash writing anywhere, so the `tier_check` pair around the dispatch is what actually catches a write to the
   main tree.
6. **When the round ends**, append what happened to `<root>/workflow/proposal/memory/lessons.md` with `>>`, following
   the rules at that file's header.
