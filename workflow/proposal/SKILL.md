---
name: proposal
description: Use when turning a confirmed idea for a new scheduling, routing or admission strategy, or any other change to srl/, into a tested, reviewed and judged change inside a dev workspace. Read by the session that talks with the person.
---

# Propose a change to srl/

A proposal round turns one idea into one tested change in `srl/`, inside a dev workspace, and keeps in the ledger
under `outputs/proposal/` what it claimed, what was reviewed, what was measured and how it ended.

## First: choose the mode, once

Ask the person once whether this round is **interactive**, where they take part in the design and approve each step,
or **non-interactive**, where they agree the record and a subagent implements it unattended, unless they already said.
The answer is the record's `mode`, `interactive` or `noninteractive`, and never changes within a round. To switch,
close the round as `kept` and open the next one in the other mode.

- Interactive: read `interactive.md` in this folder and follow it.
- Non-interactive: read `noninteractive.md` in this folder and follow it. The person agrees the record and a subagent
  implements it unattended, with a budget and a write guard.

Both modes end in `review-half.md`. The record, the ledger and the commands are in `reference/record.md`, the
reviewer's contracts in `reference/contracts.md`.
