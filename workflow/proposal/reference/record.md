# The record and the ledger

## The record

A person writes the record. `proposal open --record <file>` checks it, adds `id`, `head_at_open`, `created`, and `base`
when it is absent, and freezes it. Later changes are `proposal amend` events.

```json
{
  "mode": "interactive",
  "kind": "performance",
  "workspace": "ws-a",
  "source": {"user": "Route long requests away from a full instance.", "spec": "docs/superpowers/specs/x-design.md"},
  "motivation": "Long requests queue behind a full instance.",
  "mechanism": "Admission no longer waits on the fullest instance.",
  "change": "Add a router strategy that skips the fullest instance.",
  "scope": ["srl/policy/**"],
  "flag": {"key": "rollout.router.strategy", "off": "base", "on": "skip_full"},
  "default_path": {"claim": "identical", "reason": "The default strategy is untouched."},
  "prediction": {"metric": "span", "direction": "decrease", "min_relative_change": 0.02,
                 "control": "base", "treatment": "head_on", "points": ["p1"], "unchanged": ["p2"],
                 "unchanged_tolerance": 0.01},
  "refutes_if": "Span does not fall at p1, or it moves at p2.",
  "points": ["p1", "p2"],
  "mechanism_signature": {"text": "Fewer admissions wait on the fullest instance.", "windows": [[1200, 1800]]},
  "risks": ["A cold instance takes too much work."],
  "complexity": "One comparison per admission.",
  "prior": null,
  "tests": ["tests/test_router.py", "-n", "16"]
}
```

| Field | Meaning |
|---|---|
| `mode` | `interactive` or `noninteractive`. Chosen once, at the start, never changed. |
| `kind` | `performance`, `fidelity`, `refactor` or `tooling`. Fixes how `judge` decides. |
| `workspace` | The dev workspace the round runs in. It exists, is active and is clean before `open`. |
| `base` | The name of a workspace, or `root` for the main checkout. It is a hard gate: whenever the prediction names points, `validated` refuses a summary whose `control` arm did not run in `base`. A workspace forked from another workspace defaults `base` to that parent, so a round that compares against root must amend `base` to `root` first. Default: the parent of `workspace`. |
| `source` | `{"user": <words>}` or `{"hypotheses": <file>, "node": <id>}`, the node confirmed at confidence 0.8 or more. `open` adds `observation`. An optional `spec` is the path of the approved spec relative to the workspace. |
| `motivation`, `mechanism`, `change` | Why, which constraint the change relaxes, and one sentence naming the single change. |
| `scope` | Path globs naming the code the change is expected to touch, for example `["srl/policy/**"]`. They are full-match globs of `tier_check.matches`, so `srl/policy/` matches nothing and `srl/policy/**` is needed. `check` lists every changed path no glob matches as a problem, except paths of the `tests` and `docs` classes, which are always allowed. A round that rebuilds the engine must also list the binary glob `srl/_engine_cpp*.so`. |
| `flag` | `{key, off, on}`, a Hydra override key with two different values, or null. |
| `default_path` | The author's claim about flag off against base, `identical` or `differs`, with a reason. The reviewer decides. |
| `prediction` | The measured field of a summary row (one of `proposal.contracts.MEASURED_FIELDS`), its direction, the least relative change at `points` (at least 0.01, the tolerance of the consumption-set gate), the most at `unchanged`, and the `control` and `treatment` arm names `validate` must use. |
| `refutes_if` | What result would refute the idea. |
| `points` | The points the plain `validate` runs. Every prediction and contract point is one of them. |
| `mechanism_signature` | What `analysis` should see, written to `expect.txt`, with optional `windows` of `[t0, t1]` for `zoom`. |
| `risks`, `complexity` | Risks, and the added work per event. |
| `prior` | The nearest ledger entry, `{id, differs}`, or null. Read `proposal ls` before writing it. |
| `tests` | The pytest arguments `open` runs for the baseline and `check` runs again. |
| `budget` | Non interactive only: `{dev_runs, wall_hours}`. An interactive record has none. A non-interactive round takes dev runs only through `dev`, and the wall clock is measured from its `opened` event and checked before a run starts, so a run already under way is never stopped. |

Arm names are per side. One configuration compared across two workspaces needs two names, for example `base` in the
parent and `head_off` in the round's workspace, because a row is `<point>/<arm>`.

## Kinds

| Kind | `judge` gives `supported` when |
|---|---|
| performance | Every contract holds, the validate gates pass, and the prediction holds. |
| fidelity | Never by itself: once the contracts hold, the verdict is `needs_human`. |
| refactor | Every contract is `identical` and holds. |
| tooling | Never by itself: the verdict is `needs_human` once the contracts hold. |

Otherwise the verdict is `not_supported`, and a fidelity or tooling round whose contracts fail is `not_supported` too.
A change under the `measuring_stick` path class makes every verdict `needs_human`.

## Amendments

`proposal amend <id> <field> --value <json> --by person|agent`, in any state but closed. `mode`, `kind`, `workspace`,
`source`, `id`, `head_at_open` and `created` are frozen. Every other field, `base` included, a person may amend.
`budget` is amendable only on a noninteractive round, as a change of its value, because an amended record is validated
again and an interactive record may not carry a budget. An agent may amend only `scope`, `risks` and `complexity`. The
amended record must still be a valid opened record. `judge` names any amended `change`, `prediction` or `refutes_if`.

## The ledger

`outputs/proposal/<workspace>/<n>/` of the main checkout.

| File | Content |
|---|---|
| `record.json`, `expect.txt`, `tests_at_open.json` | The frozen record, the expectation for `analysis`, the tests failing at open. |
| `events.jsonl`, `.events.head` | Append only, hash chained, with a sidecar holding the count and the last hash so removed trailing events are reported. Event kinds: `opened`, `note`, `amend`, `dev_run`, `implemented`, `reviewed`, `validated`, `contracts`, `judged`, `analysed`, `closed`. |
| `review/<round>/` | `review.json` and `contracts.json` of each review. |
| `validate/<round>/summary.json` | The summary the contracts of that review were checked on. |
| `verdict.json` | The last verdict. |
| `change.patch`, `docs/` | Written at close. |

`outputs/proposal/.implementing` names the one non-interactive round being implemented, `{id, workspace, path}`. It is
only an index: the write guard reads it to learn which round to look at, and the round's own events decide whether it
is still being implemented. `open` writes it for a non-interactive record and `close` clears it.

## States and commands

`opened -> implemented -> reviewed -> validated -> contracts -> judged -> [analysed] -> closed`. A review whose verdict
is `revise`, or contracts that do not hold, give `revising`, which leaves through the next passing `check`. The state
`validated` lasts only between the two events `validated` appends, so a round found in it is one whose recording
crashed, and it leaves through running `validated` again. A passing `check` is also allowed from `implemented` and
`reviewed`, for a workspace that moved after the check, and it returns the round to `implemented`.

The global option `--root` names any checkout of the repository and goes before the command.

| Command | In state | Does |
|---|---|---|
| `open --record F` | | Checks, takes the test baseline, freezes. Prints the id. |
| `check ID [--dry-run]` | opened, revising, implemented, reviewed | Clean workspace, head descends from `head_at_open`, a new head when revising, no merge, something committed, every changed path inside `scope` (tests and docs always allowed), engine sources and the compiled engine changed together, no new test failure. Run again from `implemented` after the workspace moved, or from `reviewed`, it appends a new `implemented` and so sends the change back to review. Only `opened` and `implemented` accept an unchanged head. From `revising` and from `reviewed` the head must differ from the last passing one and the commits since it must change at least one file, so a review cannot be discarded and taken again on the same code. Appends `implemented` with `head`, `fingerprint` and the path `classes`, unless `--dry-run`. |
| `reviewed ID --from DIR` | implemented | Needs the workspace clean and at the `implemented` head. Takes the reviewer's two files from `DIR`, records their sha256 and prints the review's verdict. |
| `validated ID --summary F` | reviewed, validated | Needs the same tree. When the prediction names points, its treatment must be declared in the round's workspace and its control in `base`, and every row of the round's own workspace, the treatment included, must carry the recorded fingerprint. Checks the contracts file against its sha, records the summary and recomputes the contracts. A summary that cannot be compared (a missing row, a side declared in another workspace, a failed set gate) while no contract fails on the rows it holds is refused with exit 2 and records nothing, so the review is kept. |
| `judge ID` | contracts, judged, analysed | Verifies the record, the chain, and the stored summary and contracts against their recorded sha256, writes `verdict.json`. |
| `dev ID --point F --script S` | opened, revising | Runs one point of the round through the workspace runner, in the workspace, and records its spec and what it measured under `dev/`. Counts against `budget` whatever the run returns, so a failed run is spent too; refuses past the budget or when another dev run is in flight. `S` is a path inside the workspace to its own copy of the driver. |
| `reseal ID` | | Rewrites a lost `.events.head` from the chain and appends a note saying so. A present sidecar is never rewritten, because one that disagrees is the report of a removed trailing event and belongs to a person. |
| `analysed ID --hypotheses F` | judged, analysed | Records an analysis the person chose to run. It needs a conclusion. |
| `close ID --as merged\|discarded\|kept [--yes]` | any but closed, `merged` only in judged or analysed | Prints the plan, or with `--yes` writes the patch and docs, then merges, discards or keeps. A merge plan names the commits past the head the verdict saw. |
| `note ID TEXT` | any but closed | Annotates. |
| `amend ID FIELD --value J --by W` | any but closed | Amends. |
| `scope ID` | | Classifies the diff since `head_at_open` by path class. |
| `record ID` | any | Prints the effective record, the frozen one with every amendment applied. |
| `status ID` | | Prints the state and the next step. |
| `ls [--json]` | | Lists every round. A round whose ledger cannot be read is a row with state `broken` and its problems. |

Exit 0 is success, 1 a check that did not pass or a refusal of the workspace command, 2 an input or state error.
`check` and `validated` exit 1 when they ran and the round did not pass. `close` exits 1 when the workspace command
refuses.

## Closing

`close` without `--yes` only prints what it would do, and exits 0. With `--yes` it writes `change.patch` and copies the
docs first, then runs the workspace command, and appends `closed` last, so a failure leaves the round open.

- `change.patch` is `git diff --binary <head_at_open>` of the workspace, so uncommitted changes to tracked files are in
  it and untracked files are not.
- `docs/` holds the specs and plans under `docs/superpowers/` written since the round opened, and the record's `spec`.
  Only files that resolve to a place inside the workspace are copied. A `spec` that sits in neither `specs` nor `plans`
  is filed under `specs`, and is skipped when a file of that name is there already.
- `merged` merges the workspace, `discarded` removes it, `kept` leaves it live.
- A round whose workspace is gone, which means not registered, not active, or its directory absent, closes as
  `discarded` or `kept` on the record alone, and no workspace command runs. `merged` is refused for it. The docs are
  copied whenever the workspace's directory exists, and the patch is written only when that directory is still the top
  of a readable worktree.

The `closed` event records:

| Field | Content |
|---|---|
| `result` | `merged`, `discarded` or `kept`. |
| `head` | The workspace's head when it closed. Absent when the workspace was gone. |
| `workspace` | `"gone"` when the workspace was gone. Absent otherwise. |
| `patch_sha256` | The sha256 of `change.patch`, or null when no patch was written. |
| `docs` | `{"copied": [...], "skipped": [...]}`, paths relative to `docs/` and the extra files whose name was taken. |
