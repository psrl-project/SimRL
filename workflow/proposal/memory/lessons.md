# Lessons

Things a later proposal session would otherwise rediscover: a workspace-detection quirk, a step of
the four-phase method that needed a workaround, a hand-off to `validate`/`analysis` that needed
something non-obvious. One bullet each, newest last, with the date. Never record result numbers.
Remove a bullet when it stops being true.
- 2026-11-25: A round whose product is an instrument touches both the measuring stick and the thing measured, and R2 no
  longer fails for it: the kind table describes what a kind is normally about, and only an `other` path or a class the
  change cannot explain blocks. `judge` already answers `needs_human` for any `measuring_stick` path, so there is nothing
  a block would add. This replaces an earlier bullet that told the next session to split such a round before `open`.
- 2026-11-24: A tooling round with `prediction.points: []` makes `judge` skip `prediction_outcome` entirely, so
  `prediction.unchanged` is inert and the contracts are the only thing that binds the default-path claim.
- 2026-11-26: A `refactor` round judged `supported` still has `gates_ok: false`, because the identical arms
  fail `treatment_differs` (G4). That is the expected shape, and `judge` only records it as a reason. When
  the acceptance run must be repeated on a new head, remember that a comment-only edit to an `srl/` file
  moves the code fingerprint, so the head-side rows must be re-measured before `validated` or it refuses
  the summary. A plan that names a per-change wall target should not assume the target was measured: this
  round's KV-journal commit was never attributed a share of the speedup, and one C++ memo was dropped only
  after a hit-rate measurement showed a near-zero hit rate.
- 2026-11-26: Main moving while a round is open needs no action. The `base` gate's own text binds only "whenever the
  prediction names points", so a round with `points: []` is unaffected, and `check` refusing merge commits is the unit
  saying so. Merging main in costs a `reset --hard` to undo, because `git revert -m 1` restores the tree but leaves the
  merge in `rev-list --merges`, and the hook refuses that command whatever the person said. Whether main's commits could
  even reach the contract points is an empirical question: a default-strategy point constructs `_Drain` zero times, so
  no `srl/forecast/**` change is reachable from one.
- 2026-11-26: A `default_path` contract whose `base` arm runs in `root` is only as clean as `root`'s working tree, and on
  a shared checkout that is another session's business. Measure one extra arm on a `git archive` extraction of a commit,
  under a name the contracts do not use, so a `c0` failure can be attributed instead of argued about: if the clean arm
  matches the head arm and `base` differs from both, the difference is the other session's work in progress. Keep the
  dirty arm in the contract rows, and preserve `git status` and the `git diff` md5 as evidence.
- 2026-11-29: A contract's `base` side runs on root as it stands at validate time, not at `head_at_open`, so a commit
  landing on main between `check` and validate makes a `default_path` `identical` contract compare two different
  trees and fail for a reason the change never touched. The way out that the unit accepts is to close the round as
  `kept`, fork a new workspace from root, cherry-pick the change and run the review half again there: about an hour
  for a one-line fix. Rebasing the old workspace fails `check`'s scope test and merging main in fails its merge test.
  An extra `clean` arm on a `git archive` of `head_at_open` is what told the two causes apart.
- 2026-11-29: A `fidelity` round whose flag turns on an inert instrument (an observer that places like the default) cannot
  satisfy the mandatory `wired` `differs` contract with flag off against flag on, since the instrument is meant to move no
  measured field. Pair a strategy the instrument's forecast actually steers against the default instead, with both arms
  pinned to `backend=native`, and bind the instrument's inertness as a separate `other` `identical` contract.
