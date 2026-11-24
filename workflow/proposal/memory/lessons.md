# Lessons

Things a later proposal session would otherwise rediscover: a workspace-detection quirk, a step of
the four-phase method that needed a workaround, a hand-off to `validate`/`analysis` that needed
something non-obvious. One bullet each, newest last, with the date. Never record result numbers.
Remove a bullet when it stops being true.
- 2026-11-24: No `kind` justifies a diff that touches both `srl/telemetry/**` (class `measuring_stick`) and `srl/` behavior
  paths: `tooling` allows measuring_stick but not behavior, and `refactor`, `performance` and `fidelity` allow behavior but
  not measuring_stick, so R2 fails by construction. Decide before `open` whether the telemetry goes in its own tooling round.
- 2026-11-24: A tooling round with `prediction.points: []` makes `judge` skip `prediction_outcome` entirely, so
  `prediction.unchanged` is inert and the contracts are the only thing that binds the default-path claim.
