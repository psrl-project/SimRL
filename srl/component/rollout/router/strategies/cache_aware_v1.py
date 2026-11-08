"""KV-cache-aware routing with an admission gate, ported from PSRL's smg
`cache_aware_v1` policy.

PSRL runs smg's gRPC connection mode with KV events, so its live path is the
event-driven tiered scoring, not the approximate radix tree smg falls back to
without one. `InstanceView.prefix_hit_tokens` already answers that query
exactly against this engine's own cache, in place of smg's GPU-tier overlap
estimate, so this strategy ports that path and not the approximate one.
"""

from __future__ import annotations

from ...engine import InstanceView, Request
from ..strategy import register_strategy


@register_strategy("cache_aware_v1")
class CacheAwareV1:
    """Score candidates on matched KV blocks, with a load-imbalance override
    and a per-candidate KV-capacity admission gate."""

    name = "cache_aware_v1"

    def __init__(
        self,
        balance_abs_threshold: int = 16,
        balance_rel_threshold: float = 1.5,
        balance_token_usage_threshold: float = 0.75,
        overload_token_usage_threshold: float = 1.0,
        kv_capacity_threshold: float = 1.0,
        gpu_overlap_weight: float = 1.0,
        enable_kv_admission_control: bool = True,
        reject_on_waiting: bool = True,
        record_decision_trace: bool = False,
    ) -> None:
        self.balance_abs_threshold = balance_abs_threshold
        self.balance_rel_threshold = balance_rel_threshold
        self.balance_token_usage_threshold = balance_token_usage_threshold
        self.overload_token_usage_threshold = overload_token_usage_threshold
        self.kv_capacity_threshold = kv_capacity_threshold
        self.gpu_overlap_weight = gpu_overlap_weight
        self.enable_kv_admission_control = enable_kv_admission_control
        """Both gates default on because that is what PSRL runs. Turning them
        off isolates the placement rule from the admission rule, which is a
        different question: the two are separable here only because this
        strategy owns both."""
        self.reject_on_waiting = reject_on_waiting
        self.record_decision_trace = record_decision_trace
        """Whether `select` also builds a diagnostic trace of its own
        decision, read back through `pop_decision_trace`. Off by default: the
        trace requires querying every candidate's matched tokens even on a
        branch that never looks at them (the imbalanced one), which is extra
        work only a diagnostic run should pay for."""
        self.last_decision: dict | None = None

    def _imbalance_reason(self, candidates: list[InstanceView]) -> str | None:
        """Which sub-condition trips PSRL's `is_imbalanced`, or None if none
        does. A KV-usage spread or ceiling is checked first, a request-count
        spread second, since nothing yet reports usage early in a run when
        every instance reads zero alike."""
        usages = [view.kv_utilization for view in candidates]
        if max(usages) > self.overload_token_usage_threshold:
            return "usage_ceiling"
        if max(usages) - min(usages) > self.balance_token_usage_threshold:
            return "usage_spread"
        loads = [view.n_active for view in candidates]
        high, low = max(loads), min(loads)
        if high - low > self.balance_abs_threshold and high > low * self.balance_rel_threshold:
            return "load_spread"
        return None

    def _imbalanced(self, candidates: list[InstanceView]) -> bool:
        return self._imbalance_reason(candidates) is not None

    def _admission_rejects(self, req: Request, view: InstanceView, matched_tokens: int) -> bool:
        """PSRL's `admission_rejects`. A queue of its own rejects outright, so
        placing more work there would only make it worse. Otherwise the
        candidate is rejected when the tokens still to prefill, after
        subtracting the matched prefix, would push it past its own KV-capacity
        threshold."""
        if self.reject_on_waiting and view.n_waiting > 0:
            return True
        if not self.enable_kv_admission_control:
            return False
        capacity_tokens = view.kv_blocks * view.block_size
        if capacity_tokens <= 0:
            return False
        threshold_tokens = capacity_tokens * self.kv_capacity_threshold
        used_tokens = view.committed_blocks * view.block_size
        new_tokens = max(0, req.prompt_len + req.generated - matched_tokens)
        return used_tokens + new_tokens > threshold_tokens

    def _least_loaded_admitting(
        self,
        req: Request,
        candidates: list[InstanceView],
    ) -> int | None:
        admitting = [i for i in range(len(candidates)) if not self._admission_rejects(req, candidates[i], 0)]
        if not admitting:
            return None
        return min(admitting, key=lambda i: (candidates[i].n_active, i))

    def _record_decision(
        self,
        req: Request,
        candidates: list[InstanceView],
        branch: str,
        imbalance_reason: str | None,
        chosen_index: int | None,
    ) -> None:
        """Build this decision's diagnostic trace.

        Only called when `record_decision_trace` is on. Queries every
        candidate's matched tokens regardless of which branch fired -- on the
        `imbalanced` branch that is strictly more work than `select` itself
        just did, which is the cost this flag exists to gate.
        """
        per_candidate = []
        best_instance_id = None
        best_tokens = -1
        for view in candidates:
            matched_blocks = view.prefix_hit_tokens(req) // view.block_size
            matched_tokens = matched_blocks * view.block_size
            per_candidate.append(
                {
                    "instance_id": view.instance_id,
                    "kv_utilization": view.kv_utilization,
                    "n_active": view.n_active,
                    "matched_tokens": matched_tokens,
                }
            )
            if matched_tokens > best_tokens:
                best_tokens = matched_tokens
                best_instance_id = view.instance_id
        if chosen_index is not None:
            chosen_instance_id = candidates[chosen_index].instance_id
            chosen_matched_tokens = next(
                c["matched_tokens"] for c in per_candidate if c["instance_id"] == chosen_instance_id
            )
        else:
            chosen_instance_id = None
            chosen_matched_tokens = 0
        self.last_decision = {
            "branch": branch,
            "is_imbalanced": branch == "imbalanced",
            "imbalance_reason": imbalance_reason,
            "chosen_instance_id": chosen_instance_id,
            "previous_instance_id": req.instance_id,
            "candidates": per_candidate,
            "best_hit_instance_id": best_instance_id,
            "best_hit_tokens": max(best_tokens, 0),
            "chosen_matched_tokens": chosen_matched_tokens,
        }

    def select(self, req: Request, candidates: list[InstanceView]) -> int | None:
        reason = self._imbalance_reason(candidates)
        if reason is not None:
            chosen = self._least_loaded_admitting(req, candidates)
            if self.record_decision_trace:
                self._record_decision(req, candidates, "imbalanced", reason, chosen)
            return chosen

        scored = []
        for i, view in enumerate(candidates):
            matched_blocks = view.prefix_hit_tokens(req) // view.block_size
            score = self.gpu_overlap_weight * matched_blocks
            if score > 0:
                scored.append((i, score, matched_blocks * view.block_size))
        scored.sort(key=lambda row: (-row[1], candidates[row[0]].n_active, row[0]))
        for i, _score, matched_tokens in scored:
            if not self._admission_rejects(req, candidates[i], matched_tokens):
                if self.record_decision_trace:
                    self._record_decision(req, candidates, "scored", None, i)
                return i
        branch = "scored_gated_fallback" if scored else "no_score_fallback"
        chosen = self._least_loaded_admitting(req, candidates)
        if self.record_decision_trace:
            self._record_decision(req, candidates, branch, None, chosen)
        return chosen
