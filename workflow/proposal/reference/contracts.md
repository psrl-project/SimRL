# Contracts

A contract says what must hold between two sides of a round, at named points, on named fields. The reviewer writes it
before anything runs. `review.py check` and `proposal validated` judge it from the rows of the `validate` summary.

```json
{"contracts": [
  {"id": "c0", "kind": "default_path", "surface": "the flag off", "reason": "the default path is untouched",
   "rule": "identical", "fields": ["span", "consumed_tokens", "preemptions"], "points": ["p1", "p2"],
   "sides": [{"arm": "base", "workspace": "root"}, {"arm": "head_off", "workspace": "ws-a"}]},
  {"id": "c1", "kind": "wired", "surface": "the flag on", "reason": "turning it on must alter the run",
   "rule": "differs", "fields": ["span"], "points": ["p1"],
   "sides": [{"arm": "head_off", "workspace": "ws-a"}, {"arm": "head_on", "workspace": "ws-a"}]}
]}
```

## The shape

The document holds only `contracts`, a non empty list. A contract holds exactly these keys, and `tolerance` besides
when its rule is `within`.

| Key | Content |
|---|---|
| `id` | A name, unique in the document. |
| `kind` | `default_path`, `wired` or `other`. |
| `surface`, `reason` | What is compared and why, in words. Neither is empty. |
| `rule` | `identical`, `differs` or `within`. |
| `tolerance` | A number of at least 0, only with `within`. |
| `fields` | The measured row fields compared, at least one, each among those listed below and carried by both rows. |
| `points` | The points compared, at least one, each among the record's `points`. |
| `sides` | Two entries `{arm, workspace}`, with two different arms. `workspace` is `root` for the main checkout. At least one side of at least one contract in the document names the round's own workspace. |

| Rule | Holds at a point when |
|---|---|
| `identical` | every field is equal on both sides |
| `differs` | at least one field differs |
| `within` | every field differs by at most `tolerance` relative to the larger value |

A contract holds when its rule holds at every one of its points. A `within` comparison of a field that is not a number
does not hold.

## The row fields

A contract compares only the measured fields below, which `collect.measure` and `gated_values` write into every row.
`proposal.contracts.MEASURED_FIELDS` is that list, and a test pins it to `gates.MEASURED_KEYS` and `GATED_KEYS`. A
label such as `point`, `arm`, `row_id`, `speedup`, `rerun` or `code` is refused, since a `differs` contract on one
always holds.

| Field | Meaning |
|---|---|
| `span` | Simulated time of the run. |
| `consumed_tokens`, `consumed_groups`, `tokens_per_group` | What the trainer consumed, in tokens and groups. |
| `mean_concurrency`, `peak_concurrency` | Running requests per instance, averaged and at the peak. |
| `preemptions` | Preemptions of the consumed requests. |
| `versions_done` | Weight versions the run finished. |
| `dropped` | Requests dropped. |

When either row of a point lacks a compared field, or holds it as NaN or infinity, the check names the contract, the
point and the field, and the contract does not hold, whatever its rule. A misspelled or never measured field therefore
cannot make a contract hold.

`review.py check` without `--summary` validates only the shape of the contracts. A field name that no row carries is
caught later, by `proposal validated`, after `validate` has run.

## Mandatory contracts

- With a flag, at least one `default_path` contract about the flag off.
- For `performance` and `fidelity`, at least one `wired` contract whose rule is `differs`.
- For `refactor`, every contract is `identical`, and no `wired` one is needed.

The contracts are checked against the effective record, the frozen one with every amendment applied. Get it with
`python workflow/proposal/scripts/proposal --root <root> record <id>`, and give that file, not the ledger's
`record.json`, to `review.py check --record`.

## What the checker requires of the summary

- The gates `same_code` and `same_driver` passed.
- Each side's arm ran in the workspace the contract names, as the summary's `workspaces` records.
- A row `<point>/<arm>` exists for both sides at every point.

So `validate` must name its arms exactly as the contracts and the record's prediction name them, run each side in the
named workspace, and gate them with `gates.py combine --workspace <arm>=<workspace>` when there are two workspaces.
