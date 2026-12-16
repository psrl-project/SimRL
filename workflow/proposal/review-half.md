# The review half

What every round does once its change is committed, whichever mode made it. `<id>` is the round's id, which has the
form `<workspace>/<n>`, and `<workspace>-<n>` is the same with a hyphen, for a directory name. `<root>` is the main
checkout, as `interactive.md` defines it, and `proposal` refuses to run from any other copy, so a round never runs its
own workspace's code. Every `proposal` command is
`python <root>/workflow/proposal/scripts/proposal --root <root> <command>`, written out below, and every
`tier_check.py` is `python <root>/workflow/_shared/scripts/tier_check.py`. The reviewer's scratch files and lessons
appends are in `<root>`, not in the workspace, so the workspace stays clean for `close`. Run every step from
`<root>`, or with absolute paths, since a Bash call does not keep its working directory.
`python <root>/workflow/proposal/scripts/proposal --root <root> status <id>` says where a round stands and what comes
next.

1. **Check.** `python <root>/workflow/proposal/scripts/proposal --root <root> check <id>`. It needs a clean workspace
   (the spec and the plan stay uncommitted under the ignored `docs/superpowers/`, and `close` copies them into the
   ledger), something committed since `open`, every changed code path inside the record's `scope` globs (paths of the
   `tests` and `docs` classes are always allowed), no merge commit, engine sources and binary changed together, and no
   test failing that passed at `open`. After a `revise` or a failed contract it also needs a head other than the one
   the last check passed. Exit 1 lists what to fix: fix it, commit,
   and run it again. A pass appends `implemented`, with the head and the code fingerprint. From then on `reviewed` and
   `validated` need the workspace clean and at that head. If the workspace moves after a pass, whether by a commit or
   by a rebuild, run `check` again: it is allowed while the round is `implemented` or `reviewed`, and its pass appends
   a new `implemented`, so the change is reviewed again on the tree that now stands. From `reviewed` it needs a head
   that differs from the last passing one, so a review cannot be thrown away and retaken on the same code, and an
   untracked file is dealt with by deleting it, not by checking again. From `implemented`, where no review exists yet,
   the same head is fine.
2. **Review.** Empty the scratch directory `<root>/workflow/proposal/reviewer/experiments/<workspace>-<n>/` first, so a
   file of an earlier round cannot reach `reviewed`. Take
   `python <root>/workflow/_shared/scripts/tier_check.py snapshot --state-dir /tmp/simrl_tier/<workspace>-<n>`, and
   beside it note which of the two lessons files are clean:
   `git -C <root> status --porcelain -- workflow/_shared/lessons.md workflow/proposal/memory/lessons.md` prints nothing
   for a clean one. Write the clean paths, one per line, to `/tmp/simrl_tier/<workspace>-<n>/lessons_clean.txt`, empty
   if none is clean, because a round spans many turns and memory does not survive them. Then dispatch the
   `proposal-reviewer` agent with `model: "sonnet"` and, in the prompt:
   - the id,
   - `<root>`, which it passes to `proposal --root` and runs every command from,
   - the absolute path of `<root>/outputs/proposal/<workspace>/<n>/record.json`,
   - the workspace's absolute path and `head_at_open`, which
     `python <root>/workflow/proposal/scripts/proposal --root <root> record <id>` prints,
   - the plan's absolute path, which lies in the workspace while the reviewer runs from `<root>`,
   - the scratch directory named above, as an absolute path.

   The reviewer writes the effective record, with every amendment applied, into that directory with
   `python <root>/workflow/proposal/scripts/proposal --root <root> record <id>`, then `review.json` and
   `contracts.json`. It takes no snapshot of its own. When it returns, run
   `python <root>/workflow/_shared/scripts/tier_check.py check --unit proposal-reviewer --state-dir
   /tmp/simrl_tier/<workspace>-<n>`. `<root>` is shared with other sessions, so the report may list their changes: read
   its `blocking` entries rather than trusting a bare exit code, and treat as the reviewer's own only a path it could
   have written, its scratch directory and the two lessons files. If one of those is out of bounds, show the person and
   stop. Then
   `python <root>/workflow/proposal/scripts/proposal --root <root> reviewed <id> --from <scratch directory>`, which
   prints the verdict. A malformed review or contracts file is refused with exit 2: send it back to the reviewer. A
   `revise` verdict makes the round `revising`: see Going back below.
3. **Validate.** Dispatch `validate` with the effective record (the output of
   `python <root>/workflow/proposal/scripts/proposal --root <root> record <id>`, or the file the reviewer wrote from
   it), the reviewed `contracts.json`
   (`<root>/outputs/proposal/<workspace>/<n>/review/<k>/contracts.json`, `k` the round of the last review), the
   record's `points`, the round's kind (`performance`, `fidelity`, `refactor` or `tooling`) and the workspace each arm
   must run in. A point name such as `p1` means what the spec says it
   names: you supply the workload or trace behind each point when you dispatch. Tell it the arm names in the
   record's prediction and in
   the contracts are the arm names it must use, exactly, and that the record's `flag` (`key`, `off`, `on`) says which
   override makes which arm. Ask for one `summary.json`, written by `gates.summary_document` even when every arm ran
   in one workspace (for two workspaces, from
   `python <root>/workflow/validate/scripts/gates.py combine <rows.json> <rows.json> --control <arm> --workspace
   <arm>=<workspace> ... --out <summary.json>`), because `validated` requires its six keys: `rows`, `summary`,
   `gates`, `workspaces`, `ok` and `control_failures`. Every row of an arm that ran in the round's workspace must have
   been measured on the tree `check` passed, since `validated` compares its `code.fingerprint` with the recorded
   one. Whenever the prediction names points, its `treatment` arm must run in the round's workspace and its `control`
   arm in the record's `base`. A summary `validated` cannot compare (a missing row, an arm declared in the wrong
   workspace, or a failed `same_code` or `same_driver` gate) is refused with exit 2 and the review is kept: dispatch
   again. `verdict.json` carries the review round and the number of reviews, and a round that took more than one says
   so in its reasons.
   This is a plain validate, not a held-out sweep. For a `refactor`, tell it that arms whose rows are byte-identical
   are the expected outcome, that a failing `treatment_differs` gate (G4) and `ok: false` are the point and not a
   reason to stop, and that it must still return the summary.
4. **Contracts.**
   `python <root>/workflow/proposal/scripts/proposal --root <root> validated <id> --summary <summary.json>`. It
   recomputes every contract from the rows. Exit 1 means a contract does not hold: the round is then `revising`, and
   the way out is Going back below.
5. **Judge.** `python <root>/workflow/proposal/scripts/proposal --root <root> judge <id>`. Show the person
   `<root>/outputs/proposal/<workspace>/<n>/verdict.json`: the verdict, the reasons, the prediction against the
   measurement, and whether the measuring stick was touched.
6. **Analysis, if the person wants it.** Ask whether to stop here or explain the result first, for example when it is
   not what was predicted. Never run it without asking. If they want it, dispatch `analysis` with
   `--row <summary.json>#<point>/<treatment>` as the subject and `--ref-row <summary.json>#<point>/<control>` as the
   reference, where `<summary.json>` is the one `validated` took, `--workspace` and `--ref-workspace` naming the
   workspace each of those rows ran in, since both default to `root` and the treatment row ran in the round's
   workspace, `--question` saying what to explain, which `prepare.py` requires, and
   `--expect <root>/outputs/proposal/<workspace>/<n>/expect.txt`. When it has a conclusion,
   `python <root>/workflow/proposal/scripts/proposal --root <root> analysed <id> --hypotheses <hypotheses.json>` and
   `judge` again.
7. **Close, as the person decides.** The session prepares and shows, and the person decides: never merge, discard or
   keep on your own. Ask whether to keep the workspace, discard it, or merge it. Run from `<root>`, because
   `discarded` and `merged` delete the workspace's directory, which must not be the directory the session is in.
   Every close starts with
   `python <root>/workflow/proposal/scripts/proposal --root <root> close <id> --as <merged|discarded|kept>` without
   `--yes`: show the plan, and only after the person agrees to that plan run it again with `--yes`.
   - `kept` is the normal ending in this repository. It leaves the workspace as a node to continue in later or fork
     from, and needs nothing of root.
   - `discarded` removes the workspace. Its change stays in the ledger as `change.patch`.
   - `merged` needs a judged round, and merging into root is a separate, deliberate act, not the routine ending:
     `workspace merge` into root refuses while root holds any uncommitted change, and root is shared, so it is usually
     dirty with other sessions' work. It goes in this order:
     1. Run `close <id> --as merged` without `--yes` and read the blockers. If root is dirty only with the reviewer's
        lessons appends, go on. If another session's work blocks it, show the person and stop.
     2. The lessons files are append-only for every session, so another session's append looks the same as the
        reviewer's in a diff. Read `/tmp/simrl_tier/<workspace>-<n>/lessons_clean.txt` from step 2, not your memory. If
        the file is missing, treat both paths as dirty and stop. Commit a lessons path only if it is listed there and
        `git -C <root> diff -- <path>` now shows nothing but appended lines. A path that was already dirty before the
        reviewer ran is never committed by this session: stop and show the person, because it holds another session's
        lines. Commit what is allowed with one narrow command, for example
        `git -C <root> commit -m "docs(lessons): the proposal reviewer's notes" -m "Co-Authored-By: <your trailer>"
        -- workflow/_shared/lessons.md workflow/proposal/memory/lessons.md`, naming only the allowed paths and ending
        with your own `Co-Authored-By:` trailer line. Never stash or revert. If the reviewer appended nothing,
        the commit exits non-zero with "nothing to commit", which is fine: go on to the next sub-step.
     3. Run the dry run again and show it.
     4. Only if the person decides to merge, run `close <id> --as merged --yes`.
   - A workspace whose parent is another dev workspace merges into that parent and needs no clean root, so the lessons
     step does not apply there.
   - A round whose workspace is already gone, removed or merged by hand, closes as `discarded` or `kept` on the record
     alone and never as `merged`.

## Going back

A workspace that moved after a passing `check` is not stuck: run `check` again, then step 2.

A `revise` review, a failed contract or a failed `check` after a fix leaves the round `revising` or `opened`, and the
way out is always step 1 (`check`), then step 2 and everything after it, so a new review writes new contracts. To fix:

- When a plan task covers the finding, run it through the implementation phase of the mode: the
  `subagent-driven-development` phase of `interactive.md`, or a fresh dispatch of the `proposal` subagent as step 4 of
  `noninteractive.md` describes.
- When there is no new plan to run `subagent-driven-development` on, fix it directly in the workspace and commit.
- When the finding changes what was agreed, the change, scope or prediction, amend the record with the person
  (`python <root>/workflow/proposal/scripts/proposal --root <root> amend <id> <field> --value <json> --by person`)
  before touching the code.
