---
name: proposal
description: Use when a non-interactive proposal round has been opened and its record agreed, to implement that record unattended inside its dev workspace. Writes code, tests and commits, never closes the round, never claims a speedup.
model: inherit
effort: high
tools: Read, Write, Edit, Bash, Grep, Glob, Skill
hooks:
  PreToolUse:
    - matcher: "Edit|Write|NotebookEdit"
      hooks:
        - type: command
          command: "python /apdcephfs_zwfy/share_303760348/lhy/SimRL/workflow/proposal/scripts/proposal guard || exit 2"
    - matcher: "Bash"
      hooks:
        - type: command
          command: "python /apdcephfs_zwfy/share_303760348/lhy/SimRL/workflow/proposal/scripts/proposal guard-bash || exit 2"
---

**REQUIRED: Read `workflow/proposal/AGENT.md` and follow it.**
