# Plain validate: drain-resume-clock/1 (kind fidelity, no speedup claimed)

Change: `_Drain.run` resumes a weight publish at `max(self.t, self.resume_at)` instead of `self.resume_at`.
Arms: `base` (workspace `root`, main checkout at 155f16b, `srl/` clean), `head` (workspace `drain-resume-clock`, 869c749),
and the extra reference arm `clean` (`git archive` of d7248c5, the round's `head_at_open`). `clean` is not in `summary.json`.
Driver: `workflow/validate/experiments/drain_resume_clock.py` (gitignored, md5 0a29b9f4630f9f986ae0eba4098a58d2 in all three trees).
Gated summary: `outputs/simulate/drain_resume_clock/summary.json` (`ok` true, `control_failures` empty).
Per-field base vs clean vs head: `outputs/simulate/drain_resume_clock/comparison_base_clean_head.json`.

## In plain words

- **c0 real question, does head equal clean at `disagg_default`: yes.** Every field, including `span` to the last bit
  (60.19665410000931), is identical. The change does not touch a default-strategy point.
- **c1 real question, does head differ from clean at `disagg_inventory_deadline`: yes.** `span` 35.01088709999998 to
  34.85124470000001 (-0.456%), `mean_concurrency` 12.6848 to 12.6227 (-0.49%), `peak_concurrency` 19 to 23.
  `preemptions` is 0 on both. This is wired, with 2,112 of 2,824 applied publishes in the head run straddling (3,018 interrupts scheduled), which is
  the case the changed line corrects.
- **c2, consumed work within 1% between clean and head: yes, exactly equal.** `consumed_tokens` 112652 and
  `consumed_groups` 192 on both, 12 of 12 versions, not livelocked.
- **How base relates to both.** At `disagg_default` base matches clean and head on every field except `span`, which is
  60.20064730001029 against 60.19665410000931 (+3.99e-3 s, the same size the previous round saw). So **c0 as written
  (base vs head, identical on `span`) fails on that one field**, and head is not the cause: head equals clean.
  The cause is not dirt in `root`. `root` is no longer dirty in `srl/`; the other session's rewrite was committed as
  155f16b ("resource lifecycle ...", 52 files, replaces `SimConfig.colocate` by `shared_gpus`). Base is therefore 155f16b
  and head is d7248c5 plus the one-line fix, so base vs head carries that commit as well as the fix. Which part of
  155f16b moves the default span was not isolated. At `disagg_inventory_deadline` base also differs from head and
  from clean: base span 35.01572439999996 is 4.8e-3 s above clean (same refactor, as at the default point), and head is
  0.1645 s below base, of which 0.1596 s is the fix. Base's `mean_concurrency` and `peak_concurrency` equal clean's.
  So c1's `differs` passes against base and also against clean, so it does not pass for the wrong reason, and c2 passes
  either way.

## Setup facts

- `root` at the base runs: `git rev-parse HEAD` 155f16bae55c6e1bc14f398d4bc7b658a061e2c0;
  `git status --porcelain` is ` M workflow/proposal/memory/lessons.md` and `?? notes/design/wall-time-hotspots.md`;
  `md5(git diff)` e9d3cbaf555eefae22d5d1aa309e8024 (that diff is only the lessons file). Saved as
  `base_root_status.txt`, `base_root_diff_md5.txt`, `base_root_head.txt` next to the summary. Preflight: `dirty_srl_files`
  empty, no blocking; warning `SIMRL_KV_CACHE is unset`.
- `clean`: extraction of d7248c5 into `/tmp/drc_clean`, 1346 files each checked with `git hash-object` against
  `git ls-tree -r -z`, 0 mismatches. Launched from inside it with `SIMRL_CODE_ROOT=/tmp/drc_clean`,
  `SIMRL_CODE_FINGERPRINT=git-archive-d7248c596dd3d1d249c8576945f440ef8121f9d4`, `PYTHONPATH=/tmp/drc_clean`. `srl.__file__`
  printed and asserted under the tree on every run: `/tmp/drc_clean/srl`, `<root>/srl`, `<workspace>/srl`.
- Interpreter confirmed as `/apdcephfs_zwfy/share_303760348/lhy/anaconda3/envs/dryrun-rl/bin/python` in every command.
- Workspace `drain-resume-clock` `git status --porcelain` empty after the runs. `tier_check check --unit validate`: no blocking.
- Every arm pins `backend=native`. Telemetry off for all rows, no seed variance measured (deterministic).

## The `disagg_inventory_deadline` point had to change workload

The point as specified (`goodput_oracle_base.py`'s config, `kv_blocks=240`, no concurrency cap) does engage the drain
(2,348 interrupts scheduled across 5,152 drain runs, 1,482 applied, 972 of them straddling, at the original config), but the run **livelocks
at 11 of 12 versions with 176 groups** on every arm and `base`, `head` and `clean` came out byte-identical. A livelocked
row fails the `consumed_groups` gate and its identical result is not wiring evidence.
So its point sets `kv_blocks=960` and `max_concurrent_seqs_per_instance=16`; `disagg_default` is unchanged.

This was chosen after looking, so read c1 as a wiring demonstration at one point, not as a typical effect size.
Exploration grid, 20 cells of kv_blocks {480, 720, 960, 1200} x cap {0, 8, 12, 16, 24}, clean vs head (files
`drc_grid_clean.txt`, `drc_grid_head.txt`, `drc_explore.py` in the output directory): 1 cell livelocks on both
(480/cap 12), **4 differ** (cap 8 at kv 720, 960, 1200 with span about -0.023 s each, and 960/cap 16, the chosen point,
span -0.16 s), and **15 are byte-identical** even though hundreds to thousands of publishes straddle in them. The decision
loop is mostly insensitive to the corrected finish times, which matches the recorded eps-tie behaviour of this strategy.
The cap-8 cells differ by a smaller margin and `peak_concurrency` and `preemptions` do not move there.

## Not established

- Any performance effect. The prediction's `span` direction `decrease` by 1% at named points is moot: `points` is empty and no speedup is claimed.
- How often the fix changes a run. 4 of 19 completing grid cells moved; one was chosen as the point.
- Whether the base vs clean span difference at `disagg_default` (3.99e-3 s, from 155f16b) is intended. Not investigated here.
- The refutes_if clause "drain finish times within 1e-6 of an engine driven by the Simulator's rule" is a unit-level claim not checked by these runs.
- Single deterministic workload per point, no seeds, analytic cost model, not a real-engine run.
