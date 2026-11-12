"""Readers of what an agentic run's resumed turns found cached, and where the work and the KV went.

`resume_cache` is the cache hit of each resumed turn against what its instance did while the session was away.
`instance_load` is per instance, the work its pinned trajectories carry and how saturated it was. `residency`
splits KV token-seconds and computed prefill between the trajectories a training step consumed and the ones
it never did.
"""

from __future__ import annotations

import bisect
import collections
from typing import Any

from ..timeline import Check
from .agentic_trace import FleetTrace, bin_labels, bin_of, overlap, read_trajectories, summarise
from .base import Reader, ReaderContext, register_reader


@register_reader("resume_cache")
class ResumeCache(Reader):
    """What a resumed turn found cached, against what the instance did while it was away."""

    keys = ("resume_cache",)
    requires = ("request", "rollout_step", "instance")

    def __init__(self) -> None:
        self._checks: list[Check] = []

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        store = ctx.store
        rids = read_trajectories(store)
        fleet = FleetTrace(store)
        block_tokens = (ctx.cfg.kv_blocks * ctx.cfg.block_size) if ctx.cfg is not None and ctx.cfg.kv_blocks else None
        usage_edges = [0.5, 0.7, 0.9, 0.97]
        churn_edges = [0.25, 0.5, 1.0, 2.0]
        away_edges = [2.0, 10.0, 30.0, 100.0]
        free_edges = [0.25, 0.5, 1.0, 2.0]
        by_free: dict[int, list] = collections.defaultdict(list)
        by_usage: dict[int, list] = collections.defaultdict(list)
        by_churn: dict[int, list] = collections.defaultdict(list)
        by_away: dict[int, list] = collections.defaultdict(list)
        usage_away: dict[tuple[int, int], list] = collections.defaultdict(list)
        by_instance: dict[int, list] = collections.defaultdict(list)
        by_class: dict[str, list] = collections.defaultdict(list)
        cross = [0, 0, 0]
        cross_low = [0, 0]
        recompute_resume = reprefill_turn = fresh_total = prompt_total = computed_est = 0
        n_resumed = 0
        for r in rids.values():
            for turn in r.turns:
                computed_est += (
                    max(0, (turn.ctx_start if turn.kind == "resume" else turn.prompt) - turn.hit) + turn.reprefill
                )
                reprefill_turn += turn.reprefill
                if turn.kind != "resume":
                    prompt_total += turn.prompt
                    continue
                fresh_total += turn.fresh
                n_resumed += 1
                cached = min(1.0, turn.hit / turn.ctx_start) if turn.ctx_start else 1.0
                recompute = max(0, turn.ctx_start - turn.fresh - turn.hit)
                recompute_resume += recompute
                mean_u, peak_u = fleet.kv_window(turn.prev_instance, turn.away0, max(turn.away1, turn.away0 + 1e-9))
                churn = fleet.churn(turn.prev_instance, turn.away0, turn.away1)
                away = turn.away1 - turn.away0
                row = (cached, recompute, turn.ctx_start, turn.fresh)
                ub = bin_of(peak_u, usage_edges)
                by_usage[ub].append(row)
                if block_tokens:
                    by_churn[bin_of(churn / block_tokens, churn_edges)].append(row)
                if block_tokens:
                    free_tokens = max(
                        1.0, (1.0 - fleet.kv_at(turn.prev_instance, turn.away0)) * block_tokens - turn.ctx_start
                    )
                    by_free[bin_of(churn / free_tokens, free_edges)].append(row)
                ab = bin_of(away, away_edges)
                by_away[ab].append(row)
                usage_away[(ub, ab)].append(row)
                by_instance[turn.prev_instance].append(row)
                by_class["consumed" if r.consumed else "unconsumed"].append(row)
                cross[0] += 1
                if turn.instance != turn.prev_instance:
                    cross[1] += 1
                    cross_low[0] += 1
                    cross_low[1] += 1 if cached < 0.05 else 0
        total_computed = sum(fleet.computed.values())
        self._checks.append(
            Check(
                "turn_decomposition_covers_computed_prefill",
                abs(computed_est - total_computed) <= 0.10 * total_computed,
                f"request-row estimate {computed_est} vs rollout_step n_prefill_computed {total_computed:.0f}. "
                "Turns still running at the end are absent from the request rows.",
            )
        )
        shape = {
            "free_edges": free_edges,
            "usage_edges": usage_edges,
            "churn_edges_over_pool": churn_edges,
            "away_edges_s": away_edges,
        }
        return {
            "resume_cache": {
                "pool_tokens_per_instance": block_tokens,
                "n_resumed_turns": n_resumed,
                "tokens": {
                    "fresh_prompt": prompt_total,
                    "fresh_tool": fresh_total,
                    "recompute_at_resume": recompute_resume,
                    "reprefill_inside_turn": reprefill_turn,
                    "computed_estimate": computed_est,
                    "computed_rollout_step": total_computed,
                    "recompute_at_resume_share": recompute_resume / max(1, recompute_resume + reprefill_turn),
                },
                "by_peak_kv_usage_while_away": {
                    n: summarise(by_usage[i]) for i, n in enumerate(bin_labels(usage_edges))
                },
                "by_churn_over_pool_while_away": {
                    n: summarise(by_churn[i]) for i, n in enumerate(bin_labels(churn_edges))
                }
                if block_tokens
                else None,
                "by_churn_over_free_pool_at_park": {
                    n: summarise(by_free[i]) for i, n in enumerate(bin_labels(free_edges))
                }
                if block_tokens
                else None,
                "by_away_seconds": {n: summarise(by_away[i]) for i, n in enumerate(bin_labels(away_edges, "s"))},
                "usage_by_away": {
                    f"{un} x {an}": summarise(usage_away[(i, j)])
                    for i, un in enumerate(bin_labels(usage_edges))
                    for j, an in enumerate(bin_labels(away_edges, "s"))
                    if usage_away[(i, j)]
                },
                "by_instance_parked_on": {str(i): summarise(by_instance[i]) for i in sorted(by_instance)},
                "by_class": {k: summarise(v) for k, v in by_class.items()},
                "resumed_on_another_instance": {
                    "turns": cross[0],
                    "other_instance": cross[1],
                    "share": cross[1] / max(1, cross[0]),
                    "of_those_under_5pct_cached": cross_low[1],
                },
                **shape,
            }
        }

    def checks(self, ctx: ReaderContext) -> list[Check]:
        return self._checks


@register_reader("instance_load")
class InstanceLoad(Reader):
    """Per instance: the work its pinned trajectories carry, what it computed, and how saturated it was."""

    keys = ("instance_load",)
    requires = ("request", "rollout_step", "instance")

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        store = ctx.store
        rids = read_trajectories(store)
        fleet = FleetTrace(store)
        instances = sorted(fleet.busy)
        fresh = collections.Counter()
        decode_all = collections.Counter()
        fresh_c = collections.Counter()
        decode_c = collections.Counter()
        pinned = collections.Counter()
        pinned_c = collections.Counter()
        last_consumed = collections.defaultdict(float)
        tool_wait_c = collections.Counter()
        moved = 0
        for r in rids.values():
            if r.admit_instance is not None:
                pinned[r.admit_instance] += 1
                if r.consumed:
                    pinned_c[r.admit_instance] += 1
            for turn in r.turns:
                f = turn.fresh
                fresh[turn.instance] += f
                decode_all[turn.instance] += max(0, turn.decode)
                if r.consumed:
                    fresh_c[turn.instance] += f
                    decode_c[turn.instance] += max(0, turn.decode)
                    if turn.kind == "resume":
                        tool_wait_c[turn.instance] += turn.away1 - turn.away0
                if turn.kind == "resume" and turn.instance != turn.prev_instance:
                    moved += 1
            if r.consumed and r.complete_t is not None and r.turns:
                last_consumed[r.turns[-1].instance] = max(last_consumed[r.turns[-1].instance], r.complete_t)
        bucket = 100.0
        horizon = fleet.end
        out = []
        for i in instances:
            ts, vals = fleet.kv[i]
            kv_buckets = []
            for b in range(int(horizon // bucket) + 1):
                kv_buckets.append(round(fleet.kv_window(i, b * bucket, (b + 1) * bucket)[0], 3))
            work = fleet.has_work.get(i, [])
            worked = sum(b - a for a, b in work)
            covered = 0.0
            rows = fleet.seg.get(i, [])
            starts = fleet.seg_t0.get(i, [])
            for a, b in work:
                k = max(0, bisect.bisect_right(starts, a) - 1)
                while k < len(rows) and rows[k][0] < b:
                    covered += overlap(rows[k][0], rows[k][1], a, b)
                    k += 1
            hi = sum(1 for v in vals if v >= 0.9)
            out.append(
                {
                    "instance": i,
                    "pinned_rids": pinned[i],
                    "pinned_consumed_rids": pinned_c[i],
                    "fresh_tokens_all": fresh[i],
                    "decode_tokens_all": decode_all[i],
                    "fresh_tokens_consumed": fresh_c[i],
                    "decode_tokens_consumed": decode_c[i],
                    "computed_prefill": fleet.computed[i],
                    "recompute_prefill": fleet.computed[i] - fresh[i],
                    "decode_tokens_engine": fleet.decode[i],
                    "busy_s": fleet.busy[i],
                    "segments": fleet.n_segments[i],
                    "engine_steps": fleet.n_steps[i],
                    "seconds_with_work": worked,
                    "seconds_with_work_and_no_segment": max(0.0, worked - covered),
                    "last_consumed_completion": last_consumed.get(i),
                    "mean_kv_usage_by_100s": kv_buckets,
                    "seconds_kv_at_least_0.9": sum(
                        overlap(ts[k], ts[k + 1] if k + 1 < len(ts) else ts[k], 0.0, horizon)
                        for k, v in enumerate(vals)
                        if v >= 0.9
                    ),
                    "samples_kv_at_least_0.9": hi,
                }
            )
        return {"instance_load": {"per_instance": out, "turns_resumed_on_another_instance": moved, "horizon": horizon}}


@register_reader("residency")
class Residency(Reader):
    """KV token-seconds and computed prefill of the consumed trajectories against the ones never consumed."""

    keys = ("residency",)
    requires = ("request", "instance_detail")

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        store = ctx.store
        rids = read_trajectories(store)
        consumed = {rid for rid, r in rids.items() if r.consumed}
        kv_s = {"consumed": 0.0, "unconsumed": 0.0}
        run_s = {"consumed": 0.0, "unconsumed": 0.0}
        for stream in sorted(s for s in store.list_streams() if s.startswith("instance_detail/")):
            before = None
            for rec in store.iter(stream):
                t = rec["t"]
                if before is not None and t > before[0]:
                    dt = t - before[0]
                    for key, info in before[1].items():
                        cls = "consumed" if key in consumed else "unconsumed"
                        kv_s[cls] += info["ctx"] * dt
                        run_s[cls] += dt
                before = (t, {int(k): v for k, v in rec["running_len"].items()})
        tokens = {"consumed": collections.Counter(), "unconsumed": collections.Counter()}
        for rid, r in rids.items():
            cls = "consumed" if r.consumed else "unconsumed"
            for turn in r.turns:
                tokens[cls]["fresh"] += turn.fresh
                tokens[cls]["decode"] += max(0, turn.decode)
                if turn.kind == "resume":
                    tokens[cls]["recompute_at_resume"] += max(0, turn.ctx_start - turn.fresh - turn.hit)
                    tokens[cls]["resumed_turns"] += 1
                tokens[cls]["reprefill_in_turn"] += turn.reprefill
        total_kv = sum(kv_s.values())
        total_recompute = sum(c["recompute_at_resume"] + c["reprefill_in_turn"] for c in tokens.values())
        return {
            "residency": {
                "rids": {"consumed": len(consumed), "unconsumed": len(rids) - len(consumed)},
                "running_kv_token_seconds": kv_s,
                "running_kv_share_unconsumed": kv_s["unconsumed"] / total_kv if total_kv else None,
                "running_request_seconds": run_s,
                "tokens": {k: dict(v) for k, v in tokens.items()},
                "recompute_share_unconsumed": sum(
                    tokens["unconsumed"][k] for k in ("recompute_at_resume", "reprefill_in_turn")
                )
                / total_recompute
                if total_recompute
                else None,
            }
        }
