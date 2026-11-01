# Staleness post 2 drivers and what they and the sweep tree show

Drivers for the second staleness post, plus the analyses of the finished
`outputs/simulate/staleness_throughput/` sweep tree that Part III draws on.

| Script | Question |
|---|---|
| `run_l1_violations.sh` | Does an L1-only bound hold per training batch, or only on average? |
| `run_matched_staleness.sh` | What does each framework reach at an equal *achieved* maximum staleness? |

Both run in the regime `staleness_throughput/blog_part2.env` pins: batch 16,
group 8, 10 versions (50 for the violation runs), response cap 38912, two
rollout instances at TP1, training TP2/PP3. Runs land in
`outputs/simulate/staleness_post2/`.

## Reading a finished run

Every number below comes from one reduction of a run's `request` stream,
`srl.diagnosis.staleness.staleness_breakdown(JsonlStore(run_dir / "logs"))`:

- effective throughput is consumed tokens over the span;
- waste is the share of generated tokens carried by `drop` rows;
- achieved max staleness is the largest `staleness_true` on a `consume` row;
- preemptions, aborts and re-prefill tokens per consumed trajectory are the
  sums of `num_preemptions`, `num_aborts` and `reprefill_tokens` over
  `consume` rows, divided by the 1280 consumed trajectories.

Waste counts only tokens a `drop` row labels. A group that finishes and is
never sampled leaves no row, so a sampler that filters without cancelling
reports no waste for work it has abandoned. Count generated-and-never-used
tokens separately when comparing such a sampler with one that cancels.

## The NeMo-RL ladder: L1, then L3, then L2

`ready_first`, `weight_fifo` and `windowed` share `_gate_window()`, so their
admission is the same. `ready_first` adds nothing (L1 alone); `weight_fifo`
adds an L3 version filter at sampling; `windowed` adds an L2 cancel at publish
on top of that. Each ran 1280 trajectories over 10 versions.

| knob | ready_first S / eff | weight_fifo S / eff | windowed S / eff | L3 marginal (wf / rf) | L2 marginal (w / wf) |
|---|---|---|---|---|---|
| 1 | 0 / 1403 | 0 / 1403 | 0 / 1403 | 1.000 | 1.000 |
| 2 | 3 / 1945 | 2 / 1844 | 2 / 1844 | 0.948 | 1.000 |
| 3 | 4 / 1808 | 3 / 1695 | 3 / 1722 | 0.938 | 1.016 |
| 4 | 6 / 1812 | 4 / 1718 | 4 / 1719 | 0.948 | 1.001 |
| 5 | 6 / 1833 | 5 / 1715 | 5 / 1731 | 0.936 | 1.010 |

S is the achieved maximum staleness; eff is effective throughput in tokens/s.

- L3 buys the bound: it lowers achieved staleness by 1 to 2 versions at
  every knob above 1, at a 5 to 6 percent throughput cost at equal knob.
- L2 buys no bound. Achieved staleness is identical with and without it,
  because the L3 filter already keeps stale groups out of every batch.
- `weight_fifo` reports 0.0 percent waste at every knob. That is the
  accounting, not the absence of discards. At knob 2 its consumed tokens
  (12,629,806) and span (6848 s) equal `windowed`'s exactly, and the tokens in
  groups it left below the sampling floor (754,010) equal the tokens
  `windowed` drops (754,010). Counting those, `weight_fifo` discards 5.6, 8.6,
  6.2 and 6.2 percent at knobs 2 to 5, against `windowed`'s 5.6, 7.7, 6.7 and
  5.9 percent.

## What loosening an L1-only quota does

Per consumed trajectory, with effective throughput in tokens/s:

| preset | knob | S | eff | preempt | abort | re-prefill tok |
|---|---|---|---|---|---|---|
| areal | 1 | 3 | 1916 | 0.34 | 0.25 | 5268 |
| areal | 2 | 4 | 1848 | 4.64 | 0.99 | 14706 |
| areal | 3 | 6 | 1795 | 6.13 | 1.69 | 16882 |
| areal | 4 | 6 | 1831 | 6.63 | 2.27 | 17354 |
| areal | 5 | 8 | 1787 | 5.66 | 2.80 | 18094 |
| skyrl | 1 | 3 | 2080 | 0.36 | 0.00 | 1744 |
| skyrl | 2 | 4 | 2048 | 4.64 | 0.00 | 7939 |
| skyrl | 3 | 6 | 1992 | 6.47 | 0.00 | 9394 |
| skyrl | 4 | 6 | 1992 | 6.63 | 0.00 | 9400 |
| skyrl | 5 | 8 | 1998 | 5.66 | 0.00 | 9417 |

Effective throughput is not monotonic in the knob. It jumps from the
synchronous point (knob 0, 1403) to knob 1, then declines: 6.7 percent for
`areal` and 4.0 percent for `skyrl` by knob 5, with one reversal each (+2.0
percent at `areal` knob 4, +0.3 percent at `skyrl` knob 5). Re-prefill per
trajectory rises 3.4x and 5.4x over the same range, and across the ten
points effective throughput falls as re-prefill rises (Spearman -0.82).
`areal` aborts and `skyrl` does not; at equal knob `skyrl` is 1.09 to 1.12x
faster with a third to a little over half the re-prefill.

## One knob versus two, at equal achieved staleness

verl `drop` exposes admission (`num_warmup_batches`, W) and the bound
(`max_off_policy_threshold`, T) separately; TRL's `max_staleness` drives both.
Best effective throughput among verl points whose achieved staleness equals
the bound, against TRL's point at the same achieved staleness:

| achieved bound | TRL eff / waste | best verl eff / waste (W, T) | winner |
|---|---|---|---|
| 0 | 914 / 59.4 | 822 / 61.6 (1, 1) | TRL, 1.11x |
| 1 | 1709 / 22.6 | 1449 / 26.0 (1, 2) | TRL, 1.18x |
| 2 | 1608 / 22.6 | 1795 / 7.1 (1, 3) | verl, 1.12x |
| 3 | 1644 / 19.9 | 1945 / 0.0 (1, 4) | verl, 1.18x |
| 4 | 1687 / 17.1 | 1808 / 0.0 (2, 5) | verl, 1.07x |
| 5 | 1731 / 14.4 | none | verl `drop` does not reach 5 in its grid |

Across the 5 by 5 grid verl's waste is monotonic in both directions, from
0.0 percent where the admission lookahead and the bound coincide to 86.9
percent at the widest gap, with no exceedances. TRL's waste is non-zero at
every knob from 0 to 6 (59.4, 22.6, 22.6, 19.9, 17.1, 14.4, 14.3 percent),
and its achieved staleness equals its knob at each, so its bound binds
everywhere and the zero-waste corner is not reached.
