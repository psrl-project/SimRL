# The review half

What every round does once its change is committed, whichever mode made it. `<id>` is the round's id, which has the
form `<workspace>/<n>`. Where a path or a state directory needs a name, `<workspace>-<n>` is the same with a hyphen.
`proposal status <id>` says where a round stands and what comes next.

Every command here runs from `<root>`, the main checkout: the `path` of the entry whose `kind` is `"root"` in
`python workflow/_shared/scripts/workspace ls --json`. Run `proposal` as `proposal --root <root> <command>`. The
reviewer writes its scratch files and appends to the lessons files there, so a workspace stays clean for `close`.

1. **Check.** `proposal check <id>`. It needs a clean workspace, something committed since `open`, no merge commit,
   engine sources and binary changed together, and no test failing that passed at `open`. Exit 1 lists what to fix:
   fix it, commit, and run it again. A pass appends `implemented`.
2. **Review.** Take
   `python <root>/workflow/_shared/scripts/tier_check.py snapshot --state-dir /tmp/simrl_tier/<workspace>-<n>`, then
   dispatch the `proposal-reviewer` agent with `model: "sonnet"` and, in the prompt:
   - the id,
   - `<root>`, which it passes to `proposal --root` and runs every command from,
   - the absolute path of `<root>/outputs/proposal/<workspace>/<n>/record.json`,
   - the workspace's path and `head_at_open`, which `proposal --root <root> record <id>` prints,
   - the plan's path,
   - the scratch directory `<root>/workflow/proposal/reviewer/experiments/<workspace>-<n>/`.

   The reviewer writes the effective record, with every amendment applied, into that directory with
   `proposal --root <root> record <id>`, then `review.json` and `contracts.json`. It takes no snapshot of its own.
   When it returns, run
   `python <root>/workflow/_shared/scripts/tier_check.py check --unit proposal-reviewer --state-dir
   /tmp/simrl_tier/<workspace>-<n>`. A non-zero exit means it touched something it may not: show the person and stop.
   Then `proposal reviewed <id> --from <scratch directory>`, which prints the verdict. A malformed review or contracts
   file is refused with exit 2: send it back to the reviewer. A `revise` verdict sends the round back to the
   implementation phase of its mode, and then to step 1.
3. **Validate.** Dispatch `validate` with the record's `points`, the prediction's `control` and `treatment` arms, the
   reviewed `contracts.json` (`<root>/outputs/proposal/<workspace>/<n>/review/<k>/contracts.json`, `k` the round of
   the last review) and the workspace each arm must run in. Ask for one `summary.json`, from
   `python workflow/validate/scripts/gates.py combine <rows.json> <rows.json> --control <arm> --workspace
   <arm>=<workspace> ... --out <summary.json>` when the arms span two workspaces, with the arm names exactly as the
   contracts and the prediction give them. This is a plain validate, not a held-out sweep.
4. **Contracts.** `proposal validated <id> --summary <summary.json>`. It recomputes every contract from the rows.
   Exit 1 means a contract does not hold and sends the round back to the implementation phase.
5. **Judge.** `proposal judge <id>`. Show the person `<root>/outputs/proposal/<workspace>/<n>/verdict.json`: the
   verdict, the reasons, the prediction against the measurement, and whether the measuring stick was touched.
6. **Analysis, if the person wants it.** Ask whether to stop here or explain the result first, for example when it is
   not what was predicted. Never run it without asking. If they want it, dispatch `analysis` with the treatment row as
   the subject (`--row <summary.json>#<point>/<treatment>`), the control row as the reference side
   (`--ref-row <summary.json>#<point>/<control>`) and
   `--expect <root>/outputs/proposal/<workspace>/<n>/expect.txt`, where `<summary.json>` is the one `validated` took.
   When it has a conclusion, `proposal analysed <id> --hypotheses <hypotheses.json>` and `proposal judge <id>` again.
7. **Close, as the person decides.** Ask whether to merge, discard, or keep the workspace as a node to continue in
   later or fork from. Run `proposal close <id> --as <merged|discarded|kept>` without `--yes`, show the plan, and
   only after the person agrees to that plan run it again with `--yes`. `merged` needs a judged round. A round whose
   workspace is already gone, removed or merged by hand, closes as `discarded` or `kept` on the record alone and never
   as `merged`.
