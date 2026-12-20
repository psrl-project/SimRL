"""
Predict a rollout step by summing measured kernel latencies.

Every other model in this package is fitted to end-to-end server measurements, so it must be
refitted for each new model, GPU, and parallelism degree. This one composes the step from a
kernel perf table instead, which is what makes those refits unnecessary.

Two things make that harder than adding the numbers up.

A composed step costs about 48 us to predict: five GEMM lookups and one attention lookup
against interpolated surfaces: against a handful of float operations for a fitted formula. A
1000-step decode segment across 100 instances would be 100k predictions, roughly 5 seconds of
pure cost-model time.

Within one decode segment the batch size is fixed, so the five GEMM utilities are exactly
constant across the segment. When the per-request KV depth (ctxsum / n_d) is deep enough the
generation-attention utility is also nearly flat, and step cost reduces to the closed form
``max(F, alpha + beta * k)`` that ``advance.py`` sums analytically in O(1). At shallow KV
depth the utility surface is steep and the closed form is inaccurate, so a
``LatticeIntegrator`` is used instead. The cutoff is ``saturation_step_threshold``.

**That fast path is off by default, because measuring it end to end showed it does not pay.**
On the real DAPO trace (16 instances, 16 versions), against an all-lattice baseline:

    configuration            sim.run()   predict calls   simulated total   speedup   deviation
    all lattice (default)       6.055s           16310         2828.57s          1.00x      0.00%
    hybrid, threshold 1024      5.056s           15644         2698.03s      1.20x       4.62%
    closed form everywhere      5.161s           15732         2702.60s      1.17x       4.45%

The predict count barely moves (16310 to 15644, 4%) because a real workload spends most of its
predictions on prefill, which segment integration never touches. The saving of a few calls per
decode segment is invisible against that total. Meanwhile the deviation reaches 4.6%, which is
the same magnitude as this model's error against a real vLLM server (decode 4.84%), so the
approximation stops being a second-order term and starts polluting the result.

Earlier figures of 300x and above came from a single instance running one artificially long
pure-decode segment. That shape does favour the closed form, and it is not what a real trace
looks like. Set ``saturation_step_threshold`` to a finite value only if a workload is genuinely
dominated by long deep-KV decode runs, and re-measure end to end before trusting the speedup.

The threshold is a per-request KV depth (``ctxsum / n_d``), and it is a deliberately crude
proxy. Measured, the >2% single-segment errors do not spread evenly with depth: they sit
entirely at ``n_d=16`` with depth 512 or 1024, because the generation-attention utility is
non-monotone there (0.3154 at step 512, 0.2970 at 2048, 0.3363 at 4096) and a linear secant
cannot express that dip. Depth alone therefore does not identify the bad region: at ``n_d=1``
the closed form is under 0.04% everywhere, and ``n_d=64`` is under 0.5%.

A sharper criterion exists and was measured: sample the step cost at the segment's start,
midpoint, and end, and compare the midpoint against the linear interpolation of the other two.
That non-linearity correlates with the real error at 0.838, where a depth threshold correlates
at essentially zero. It costs 3 predict calls to make the routing decision. If the fast path is
ever turned back on, that is the criterion to use rather than a depth cutoff.

Known limitation. A mixed step (prefill and decode tokens in the same batch) is
approximated as context attention plus generation attention at the step's batch size, because
only the two pure phases were measured. Against the five buckets the six real mixed iterations
form, it deviates by 0.48%. But those are all near-uniform batches, which is exactly the regime
the mean-prompt-length assumption is built for. A chunked-prefill step is not that shape, and
because attention is quadratic in sequence length, spreading one request's 4096-token chunk
across the batch understates its context term severalfold. So this is the model's largest
uncharacterised approximation despite the small figure. Measuring mixed batches directly is the
fix and is out of scope here.

Tensor parallelism above 1 is validated at `tp=2` above batch 32, and the collective term is
real: `ModelOps.comm_queries` adds two all-reduces per layer, priced from a table measured
through `get_tp_group().all_reduce`: vLLM's own dispatcher, so the kernel timed is the kernel a
server runs. That distinction was measured, not assumed: on H20 at world sizes 2, 4 and 8,
`torch.distributed.all_reduce` is never what the dispatcher selects, because the custom P2P
kernel covers the entire 8-512 KiB range a decode step lives in.

Against a real `tp=2` vLLM baseline on the same grid as the `tp=1` one, decode scores 3.18% over
the 103 buckets at `requests >= 32` (better than the 4.84% above) and prefill 6.95%. The
whole-grid decode mean is 16.39%, which is not a model error at face value: the `requests 5-16`
buckets measure half the batch as slower than twice the batch at twice the KV depth, a
self-contradiction produced by four servers sharing one machine. The `requests 1-4` buckets carry
the same small-batch over-prediction documented at `tp=1`, worsened from 1.1312 to 1.3009.

Two approximations remain. The all-reduce is timed in isolation, so overlap with compute is not
represented, though it is not the dominant term here, since every phase under-predicts
(median ratio 0.9648-0.9766) where an unmodelled overlap saving worth the collective's 13.1%
share would have shown a ratio near 1.13. And every world size is measured intra-node over
NVLink, so a cross-node `tp` would be priced with the wrong interconnect. `tp=4` and `tp=8` have
collective tables but no end-to-end baseline.

## Hybrid attention and mixture-of-experts (measured on Qwen3.5-35B-A3B, 2026-10-08)

**The table below predates the `moe` kernel-table replacement and needs re-measurement.** It
was collected against `_expert_weight_seconds`, an analytical weight-read correction bolted
onto the generic dense-GEMM query (priced at the device's idealised peak bandwidth, assuming
balanced routing). That method is retired: `_moe_seconds` now sums `ModelOps.moe_queries`
against a real measured `fused_experts()` table instead (see `cost/kernel/ops/moe.py`), which
removes both approximations by construction. Keep the historical numbers here only as the
last validated baseline until the new mechanism is measured end to end and this table updated.

Two model structures beyond the dense case are priced here, with one accurate phase and one
known-inaccurate one. The accuracy table against the real vLLM TP=1 baseline:

| phase   | buckets | MRE    | median ratio | share of real engine time |
|---------|---------|--------|--------------|---------------------------|
| decode  | 194     | 9.6%   | 0.92         | 95.3%                     |
| mixed   | 5       | 38.5%  | 1.41         | 0.4%                      |
| prefill | 25      | 137.3% | 1.38         | 4.3%                      |

**Decode is the phase that matters and it works.** Two terms got it there from an initial
42.6%:

- Attention is split by layer kind. 10 of 40 layers run softmax attention and 30 run a gated
  delta net, whose prefill is LINEAR in tokens rather than quadratic. Charging all 40 as one
  kind is a ~4x error either way.
- The grouped expert GEMM's weight read was added in (then via the retired analytical
  correction, now via the `moe` table). A 64-token step activates 221 of 256 experts and must
  stream all their weights from HBM, 51.8 GiB against the 1.9 GiB an `m=token_count` GEMM
  query implies, about 16 ms of a 29 ms step and the single largest missing term in the model.

**Prefill of a hybrid model.** A GDN prefill layer is priced from its device time, not from
a standalone eager call: FlashInfer's CUTLASS DSL re-marshals every tensor argument in Python,
so an isolated benchmark is dispatch-bound at every shape this grid covers, while the engine
issues that host work asynchronously and overlaps it with the step's own GPU work. The
per-op `graph_replayed` flag selects the mode. The same reasoning does not apply to
softmax attention, whose prefill kernel is device-bound at the shapes that matter; it stays
event-timed.

What this model predicts is the engine iteration's GPU time, and it reproduces a measured TP2
prefill's kernel total to within a few percent. A tensor-parallel collective is priced from
the eager `vllm` table in every phase. A pure decode step replays a captured graph, so the
model has a `vllm_graph` alternative, but pricing decode from it measured 12.5% MRE against
the baseline's 3.4% for the eager table: the graph rows are 0.28-0.47x the eager ones at
decode sizes, more dispatch than the step actually saves. What is
still missing, all measured: the engine adds a few milliseconds per step of CPU scheduling
plus the collective's wait for the slower rank (a non-GPU term, proportionally largest for the
small prefills an agentic turn resumes with), the large prefill messages are under-priced, and
the fused RMSNorm that rides on one of the two reductions is not represented. Elementwise and
conv are not summed because the engine fuses them, so charging each measured op would double
count them.

One dead end worth not repeating: amortising the routed experts' weight read over each
expert's token share improves prefill but costs decode, the wrong trade at a 95:4 time split.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from srl.profiler.schema import Parallelism

from . import advance
from .base import AggregateCostModel, RolloutWorkload
from .segment import DEFAULT_STRIDE, LatticeIntegrator

# The collective table a pure decode step reads is a constructor argument
# (`decode_comm_backend`). The `vllm_graph` backend holds timings measured as a captured
# CUDA graph, and the premise for reading it is sound: a decode step replays a full graph
# and pays no per-call dispatch.
#
# The default stays eager because the two measurements disagree about small batches: the
# table that wins at a large resident count loses at a small one, and the references behind
# them were timed differently. `tests/test_composed_collective_phase.py` records both sides,
# so a caller that knows its deployment's resident count picks its own table rather than
# inheriting one.

# Both names appear only in annotations, never at runtime, and `from __future__ import
# annotations` keeps those lazy. Importing either eagerly would pull the parquet stack into
# `srl.cost.rollout`, which every simulator run imports for its model registry, so a run
# using a fitted model would pay a 1.9 s import and a pyarrow load it never uses.
if TYPE_CHECKING:
    from ..kernel.database import KernelDatabase
    from ..kernel.model_ops import ModelOps

# Disables the closed-form fast path: no per-request KV depth can reach it, so every decode
# segment integrates on the lattice. Measured end to end, the fast path bought 1.2x while
# costing 4.6% deviation: see the module docstring. Set a finite threshold to opt back in.
CLOSED_FORM_DISABLED = 1 << 62

# Hard ceiling on decode-segment length. No decode segment can reach this under any configured
# output cap, and the lattice is lazy, so a generous ceiling costs nothing.
_SEGMENT_CAP = 1 << 20

# Ceiling on the predict memo, ~11 MB at roughly 172 bytes per entry. Only a stride far below
# the default can reach it, and there the memo degrades to a partial cache rather than failing.
_MAX_CACHE_ENTRIES = 65536

# Ceiling on each term-level memo under `predict`, sized to hold a whole run's distinct keys.
_MAX_TERM_ENTRIES = 1 << 18


def _bounded_put(memo: dict, key, value: float) -> None:
    """
    Insert into `memo`, evicting an arbitrary entry once it is full.

    Entries are exact, so eviction only costs a recomputation, never a different answer.
    """
    if len(memo) >= _MAX_TERM_ENTRIES:
        memo.pop(next(iter(memo)))
    memo[key] = value


class _SegmentHandle:
    """Common interface returned by ``_segment_route``."""

    def total(self, k: int) -> float:
        """Return the seconds of the first ``k`` steps."""
        raise NotImplementedError

    def steps_within(self, budget: float) -> int:
        """Return the largest step count whose total fits inside ``budget``."""
        raise NotImplementedError


class _ClosedFormHandle(_SegmentHandle):
    """Delegate total/steps_within to ``advance.py``'s closed-form functions."""

    def __init__(self, F: float, alpha: float, beta: float) -> None:
        self._F = F
        self._alpha = alpha
        self._beta = beta

    def total(self, k: int) -> float:
        """Return the seconds of the first ``k`` steps."""
        return advance.elapsed(self._F, self._alpha, self._beta, k)

    def steps_within(self, budget: float) -> int:
        """Return the largest step count whose total fits inside ``budget``."""
        return advance.steps_within(self._F, self._alpha, self._beta, budget)


class ComposedRollout(AggregateCostModel):
    """Sum measured kernel latencies to price a rollout step."""

    model_type = "composed"

    def __init__(
        self,
        database: KernelDatabase,
        ops: ModelOps,
        *,
        tensor_parallel: int = 1,
        stride: int = DEFAULT_STRIDE,
        attention_backend: str | None = None,
        saturation_step_threshold: int = CLOSED_FORM_DISABLED,
        prefill_attention: str = "chunk_work",
        decode_comm_backend: str | None = None,
        gemm_backend: str | None = None,
    ) -> None:
        """
        Bind a perf table and an op list into a cost model.

        Args:
            database (KernelDatabase): Answers shape queries in seconds.
            ops (ModelOps): The per-step op list, already sharded.
            tensor_parallel (int): Ranks the model is sharded across. Must match the degree
                `ops` was built for, since `ops` is what decides whether a comm term is
                emitted.
            stride (int): Steps between decode-segment lattice nodes.
            attention_backend (str | None): Backend override. `None` uses the backend vLLM's
                own selector picks, which is what a prediction should reflect.
            saturation_step_threshold (int): Minimum per-request KV depth (ctxsum / n_d) above
                which the segment uses the closed-form advance instead of the lattice integrator.
                At this depth utilities are flat enough that step cost is well-approximated by
                ``max(F, alpha + beta * k)``. Below it the lattice is used unchanged.
            prefill_attention (str): `mean_extent` prices the prefilling set as one mean-length request
                batch and charges the cached prefix. `chunk_work` keeps the prefill
                request count and prices the work the chunks actually do.
            decode_comm_backend (str | None): Collective table a pure decode step reads.
                `None` is the eagerly timed table; `vllm_graph` is the graph-timed one. Every
                other phase reads the eager table.
            gemm_backend (str | None): GEMM table every projection reads. `None` is the default
                table, whose rows were timed with one weight tensor replayed and are therefore
                L2-resident. A table measured with the cache evicted before each call prices
                what a real step pays, because every layer reads its own weights.

        Raises:
            ValueError: If `tensor_parallel` disagrees with the degree `ops` was sharded for,
                `stride` is not positive, or `prefill_attention` is unknown.
        """
        if tensor_parallel != ops.tensor_parallel:
            # `ops` is the single source of truth: it decides both the sharded GEMM shapes and
            # whether `comm_queries` emits a term. A disagreeing argument would otherwise be
            # silently ignored, and a caller passing 2 against tp=1 ops would get an unsharded
            # prediction with every all-reduce missing and nothing saying so.
            raise ValueError(
                f"ComposedRollout got tensor_parallel={tensor_parallel!r} but its ops were "
                f"sharded for {ops.tensor_parallel!r}. Build ModelOps at the same degree."
            )
        if stride <= 0:
            # LatticeIntegrator would also reject this, but only on the first decode segment.
            # `stride` comes from config (`decode_integration_stride`), so a typo should fail at
            # construction rather than partway into a simulation.
            raise ValueError(f"ComposedRollout stride must be positive, got {stride!r}.")
        self._database = database
        self._ops = ops
        self._stride = stride
        self._saturation_step_threshold = saturation_step_threshold
        self.prefill_attention = prefill_attention
        self._backend = attention_backend or None
        # The fleet labels each instance with the degree its cost model runs at, because a
        # TP2 replica covers twice the GPUs of a TP1 one and the instance-load plot would
        # otherwise print TP1 on every row. Fitted artifacts carry their topology as
        # `parallelism`; this model's topology is the single degree it was built for.
        self.parallelism = Parallelism(tp=tensor_parallel)
        # Bounded memo on `predict`. Two sources of duplication arise in `advance_to`:
        # (1) `decode_steps_within` and `decode_segment_time` each build a fresh integrator
        #     for the same `(n_d, ctxsum)`, so identical `(n_d, ctxsum, offset)` triples
        #     are evaluated twice: a 1.75x measured redundancy on a real run_until.
        #     Not memoizing at the integrator level is intentional: each event sees a fresh
        #     ctxsum, so an integrator cache would grow unbounded with near-zero hit rate.
        # (2) `_step_time_estimate` and `_engine_step` both call `step_time` on
        #     the same batch state, doubling prefill predict calls.
        # Keying on the full frozen `RolloutWorkload` (a hashable dataclass) covers both
        # sites with one mechanism. The cap keeps memory O(1) over an unbounded simulation.
        self._predict_cache: dict[RolloutWorkload, float] = {}
        # Sized so one segment's lattice nodes fit, or arbitrary eviction would thrash and lose
        # the deduplication this exists for. A segment spans at most `_SEGMENT_CAP // stride + 2`
        # nodes: 1026 at the default stride, but 2^20 at `stride=1`, which the docs offer as the
        # exact-sum option. At ~172 bytes per entry an unbounded sizing would reach 180 MB, so
        # it is clamped: a stride that fine is inherently expensive, and paying it in repeated
        # table lookups is preferable to paying it in resident memory.
        self._predict_cache_cap = min(max(4096, _SEGMENT_CAP // stride + 2), _MAX_CACHE_ENTRIES)
        # NOTE(claude): Term memos under `predict`, keyed on the few integers each term reads,
        # which repeat far more often than whole workloads do. They must stay bit-exact, since a
        # last-bit change reorders simulation events (`tests/test_composed_term_memo.py`).
        self._gemm_comm_memo: dict[tuple[int, int, bool], float] = {}
        self._attention_memo: dict[tuple, float] = {}
        # One instance, one collective table: the term memos and the predict cache are keyed
        # without it, so a model that switched tables after pricing anything would keep
        # serving the old price out of its own memo.
        self._decode_comm_backend: str | None = decode_comm_backend
        self._gemm_backend: str | None = gemm_backend

    def step_time(
        self,
        n_tokens,
        t2,
        ctxsum,
        n_reqs: int = 0,
        prefill_ctx: float = 0.0,
        prefill_work: float = 0.0,
        prefill_reqs: int = 0,
    ) -> float:
        """
        Adapt the simulator's compact step arguments to `RolloutWorkload`, with caching.

        Overrides the base class to add the bounded memo. `advance_to` calls
        `_step_time_estimate` and `_engine_step` in sequence on the same batch
        state, so both resolve to an identical `RolloutWorkload`, and the second call is free.
        """
        workload = RolloutWorkload.from_step(
            n_tokens, t2, ctxsum, n_reqs, prefill_ctx, prefill_work, prefill_reqs
        )
        return self._cached_predict(workload)

    def _cached_predict(self, workload: RolloutWorkload) -> float:
        """Check the bounded memo and fall through to `predict` on a miss."""
        cached = self._predict_cache.get(workload)
        if cached is not None:
            return cached
        value = self.predict(workload)
        if len(self._predict_cache) >= self._predict_cache_cap:
            # Evict an arbitrary entry. Intra-event deduplication is the goal, not long-term
            # locality, so LRU would add complexity with no benefit. O(1) in CPython.
            self._predict_cache.pop(next(iter(self._predict_cache)))
        self._predict_cache[workload] = value
        return value

    def predict(self, workload: RolloutWorkload) -> float:
        """
        Predict one engine iteration by summing its kernels.

        Args:
            workload (RolloutWorkload): One iteration's token and context counts.

        Returns:
            float: Strictly positive wall-clock seconds.
        """
        request_count = max(int(workload.request_count), 1)
        token_count = max(int(round(workload.n_tokens)), 1)
        total = self._gemm_comm_sum(
            token_count, request_count, workload.phase == "decode"
        )
        # Each attention kind is multiplied by ITS OWN layer count, not by `num_layers`.
        # On a dense model `attention_layers == num_layers` and `gdn_layers == 0`, so this is
        # byte-identical to the previous form. On a hybrid model it is the difference between
        # a usable prediction and a ~4x error: Qwen3.5-35B-A3B runs softmax attention on 10 of
        # 40 layers and a gated delta net on the other 30, and the two cost functions diverge
        # by about 128x at a 32k prompt (quadratic against linear).
        total += self._ops.attention_layers * self._memo_attention_seconds(workload, request_count)
        if self._ops.gdn_layers:
            total += self._ops.gdn_layers * self._gdn_seconds(workload, request_count)
            total += self._ops.gdn_layers * self._gdn_aux_seconds(
                workload, request_count, token_count
            )
        total += self._moe_seconds(token_count)
        return total

    def _predict_uncached(self, workload: RolloutWorkload) -> float:
        """Evaluate `predict` straight from the tables, as the reference the memos must equal."""
        request_count = max(int(workload.request_count), 1)
        token_count = max(int(round(workload.n_tokens)), 1)
        total = 0.0
        for query, multiplier in self._ops.gemm_queries(
            token_count, request_count, backend=self._gemm_backend
        ):
            total += multiplier * self._database.query_gemm(query)
        comm_backend = self._decode_comm_backend if workload.phase == "decode" else None
        for query, multiplier in self._ops.comm_queries(token_count, backend=comm_backend):
            total += multiplier * self._database.query_comm(query)
        total += self._ops.attention_layers * self._attention_seconds(workload, request_count)
        if self._ops.gdn_layers:
            total += self._ops.gdn_layers * self._gdn_seconds(workload, request_count)
            total += self._ops.gdn_layers * self._gdn_aux_seconds(
                workload, request_count, token_count
            )
        total += self._moe_seconds(token_count)
        return total

    def _gdn_aux_seconds(
        self, workload: RolloutWorkload, request_count: int, token_count: int
    ) -> float:
        """
        Return one gated-delta-net layer's auxiliary kernels for one step.

        The convolution update fires once per decoding request, the gated norm once over every
        token of the batch, and the state preparation only when a prefill is present, because a
        decode step reads and writes the recurrent state inside the packed decode kernel that
        `gdn_decode` already prices.
        """
        seconds = 0.0
        if workload.ctxsum > 0:
            seconds += self._database.query_gdn_conv(
                self._ops.gdn_conv_query(batch_size=request_count, backend=self._backend)
            )
        seconds += self._database.query_gdn_norm(
            self._ops.gdn_norm_query(num_tokens=token_count, backend=self._backend)
        )
        context = self._context_extent(workload)
        if context is not None:
            seconds += self._database.query_gdn_state(
                self._ops.gdn_state_query(num_requests=context[1], backend=self._backend)
            )
        return seconds

    def _gemm_comm_sum(self, token_count: int, request_count: int, decode: bool = False) -> float:
        """
        Return the running sum `predict` reaches after its GEMM and communication terms.

        A caller that keeps adding from this value performs the same float operations in the
        same order as the uncached path, so the result is bit-identical.

        `decode` names the phase for the memo key and for the backend switch. With no
        `decode_comm_backend` set both phases read the same table, but the key still keeps a
        per-phase switch from serving a prefill value to a decode step.
        """
        key = (token_count, request_count, decode)
        cached = self._gemm_comm_memo.get(key)
        if cached is not None:
            return cached
        total = 0.0
        for query, multiplier in self._ops.gemm_queries(
            token_count, request_count, backend=self._gemm_backend
        ):
            total += multiplier * self._database.query_gemm(query)
        comm_backend = self._decode_comm_backend if decode else None
        for query, multiplier in self._ops.comm_queries(token_count, backend=comm_backend):
            total += multiplier * self._database.query_comm(query)
        _bounded_put(self._gemm_comm_memo, key, total)
        return total

    def _memo_attention_seconds(self, workload: RolloutWorkload, request_count: int) -> float:
        """Return `_attention_seconds`, memoized on the integer extents it depends on."""
        key = self._attention_key(workload, request_count)
        cached = self._attention_memo.get(key)
        if cached is not None:
            return cached
        seconds = self._attention_from_key(*key)
        _bounded_put(self._attention_memo, key, seconds)
        return seconds

    def _attention_key(self, workload: RolloutWorkload, request_count: int) -> tuple:
        """
        Return the integers `_attention_seconds` reads from a workload, and nothing else.

        The last element is the batch the generation query runs over, which is the decoding
        request count rather than `request_count`. The prefilling requests' attention is the
        context query, so counting them in the decode kernel's batch reads its KV history
        `(n_d + n_p) / n_d` times over. A caller that did not separate the two leaves the
        prefilling count to the reduction, which is the same one the context query prices.

        The C++ engine derives the same key in `bindings.cc`, so a change here must be
        mirrored there.
        """
        context = self._context_extent(workload)
        prefill_count = context[1] if context is not None else 0
        decode_requests = max(request_count - prefill_count, 1)
        generation = None
        if workload.ctxsum > 0:
            generation = max(int(workload.ctxsum // decode_requests), 1)
        return (context, generation, decode_requests)

    def _context_extent(self, workload: RolloutWorkload) -> tuple[int, int] | None:
        """
        Return the `(seq_len, request_count)` pair that prices the prefilling set.

        `mean_extent` reproduces the weighted-mean extent and the equivalent request
        count from the two moments. `chunk_work` keeps the measured request count and
        reduces the lengths to the one whose triangle carries the same work. Both are exact when
        the extents are equal and no key is cached.
        """
        if workload.sum_l2 <= 0:
            return None
        extent_sum = workload.prefill_ctx or workload.n_tokens
        if self.prefill_attention == "mean_extent":
            return (
                max(int(workload.sum_l2 // extent_sum), 1),
                max(int(round(extent_sum**2 / workload.sum_l2)), 1),
            )
        count = workload.prefill_reqs or max(
            int(round(extent_sum**2 / workload.sum_l2)), 1
        )
        # A missing work figure means the caller could not separate computed tokens
        # from cached ones, so the extents are the chunks.
        work = workload.prefill_work or workload.sum_l2 / 2.0
        return (max(int(round(math.sqrt(2.0 * work / count))), 1), count)

    def _attention_from_key(self, context, generation, decode_requests: int) -> float:
        """Return one layer's attention cost from its key, summed in `_attention_seconds`'s order."""
        seconds = 0.0
        if context is not None:
            seq_len, prefill_reqs = context
            seconds += self._database.query_attention(
                self._ops.attention_query(
                    "context", batch_size=prefill_reqs, seq_len=seq_len, backend=self._backend
                )
            )
        if generation is not None:
            seconds += self._database.query_attention(
                self._ops.attention_query(
                    "generation", batch_size=decode_requests, step=generation, backend=self._backend
                )
            )
        if seconds == 0.0:
            seconds = self._database.query_attention(
                self._ops.attention_query(
                    "generation", batch_size=decode_requests, step=1, backend=self._backend
                )
            )
        return seconds

    def cpp_term_spec(self) -> dict | None:
        """
        Describe what the C++ engine needs to assemble `step_time` from its own term memos.

        The engine calls `_gemm_comm_sum` and `_attention_from_key` only on a memo miss and
        sums the terms in `predict`'s order. `prefill_attention` selects the reduction the
        engine's own key derivation must apply.

        Returns:
            dict | None: The spec, or None if the model has a gated delta net or routed
                experts, which the C++ side does not assemble.
        """
        if self._ops.gdn_layers or self._ops.num_experts:
            return None
        return {
            "attention_layers": int(self._ops.attention_layers),
            "prefill_attention": self.prefill_attention,
        }

    def _clear_term_memo(self) -> None:
        """Drop the term-level memos, for tests that compare against a cold model."""
        self._gemm_comm_memo.clear()
        self._attention_memo.clear()

    def _moe_seconds(self, token_count: int) -> float:
        """Return one step's routed-expert cost, summed over every MoE layer (0 if dense).

        Replaces the retired `_expert_weight_seconds` analytical weight-read correction. The
        `moe` kernel table is measured directly off vLLM's real `fused_experts()` dispatch
        (the Triton grouped GEMM `UnquantizedMoeBackend.TRITON` selects on this hardware), so
        it already carries both the compute AND the activated-expert weight-read traffic the
        old correction approximated analytically at the device's idealised peak bandwidth.
        See `srl/cost/kernel/sol.py::moe_sol` for the roofline that normalises it into utility.
        """
        # `getattr` rather than a direct call: `_ops` is a protocol satisfied by test doubles
        # and by any future op list, and a dense model has no reason to implement this.
        # Absent or empty means dense, which is zero.
        queries = getattr(self._ops, "moe_queries", None)
        if queries is None:
            return 0.0
        total = 0.0
        for query, multiplier in queries(token_count):
            total += multiplier * self._database.query_moe(query)
        return total

    def _attention_seconds(self, workload: RolloutWorkload, request_count: int) -> float:
        """Return one layer's attention cost, adding both phases for a mixed step."""
        seconds = 0.0
        context = self._context_extent(workload)
        prefill_count = context[1] if context is not None else 0
        decode_requests = max(request_count - prefill_count, 1)
        if context is not None:
            # The pair describes the prefilling set without reference to the decoding
            # one. Deriving it from `n_tokens / request_count` instead would count
            # decoders as prompt requests, pricing one long chunk as many prompts.
            seq_len, prefill_reqs = context
            seconds += self._database.query_attention(
                self._ops.attention_query(
                    "context", batch_size=prefill_reqs, seq_len=seq_len, backend=self._backend
                )
            )
        if workload.ctxsum > 0:
            step = max(int(workload.ctxsum // decode_requests), 1)
            seconds += self._database.query_attention(
                self._ops.attention_query(
                    "generation", batch_size=decode_requests, step=step, backend=self._backend
                )
            )
        if seconds == 0.0:
            # A step with neither prompt nor context tokens still runs one attention call.
            seconds = self._database.query_attention(
                self._ops.attention_query(
                    "generation", batch_size=decode_requests, step=1, backend=self._backend
                )
            )
        return seconds

    def _gdn_seconds(self, workload: RolloutWorkload, request_count: int) -> float:
        """Return one gated-delta-net layer's cost, adding both phases for a mixed step.

        Mirrors `_attention_seconds`, but each phase takes a different axis because the
        kernels do: the chunked prefill is varlen and priced on the packed token TOTAL rather
        than a per-request length, and the recurrent decode has no history-depth axis at all,
        since the state is a fixed size whatever the KV depth.
        """
        seconds = 0.0
        if workload.sum_l2 > 0:
            # The varlen kernel sees one packed row, so the whole token count is the axis --
            # unlike softmax prefill, which is priced per request at the mean prompt length.
            seconds += self._database.query_gdn(
                self._ops.gdn_query(
                    "context",
                    total_tokens=max(int(round(workload.n_tokens)), 1),
                    backend=self._backend,
                )
            )
        if workload.ctxsum > 0:
            seconds += self._database.query_gdn(
                self._ops.gdn_query("decode", batch_size=request_count, backend=self._backend)
            )
        if seconds == 0.0:
            # A step with neither prompt nor context tokens still runs one call per layer.
            seconds = self._database.query_gdn(
                self._ops.gdn_query("decode", batch_size=request_count, backend=self._backend)
            )
        return seconds

    def decode_coeffs(self, n_d: int, ctxsum) -> tuple:
        """
        Return floor, intercept, and slope for the closed-form advance of a decode segment.

        Samples the step cost at offsets 0 and ``stride`` and returns a secant slope. The
        floor is zero because a composed model has no fitted low-load floor.

        Args:
            n_d (int): Requests decoding.
            ctxsum: Total context tokens across the batch.

        Returns:
            tuple: ``(floor, intercept, slope)`` in seconds.
        """
        batch = max(int(n_d), 1)
        first = self._step_seconds(batch, float(ctxsum), 0)
        later = self._step_seconds(batch, float(ctxsum), self._stride)
        slope = max((later - first) / self._stride, 0.0)
        return 0.0, first, slope

    def decode_segment_time(self, n_d: int, ctxsum: float, k: int) -> float:
        """Return the wall-clock seconds of k decode steps over a fixed batch."""
        if k <= 0:
            return 0.0
        return self._segment_route(n_d, ctxsum).total(k)

    def decode_steps_within(self, n_d: int, ctxsum: float, budget: float) -> int:
        """Return the largest step count whose segment time fits inside ``budget``."""
        if budget <= 0:
            return 0
        return self._segment_route(n_d, ctxsum).steps_within(budget)

    def decode_saturated_steps(self, n_d: int, ctxsum: float, k: int) -> int:
        """Return how many of k steps run above the low-load floor."""
        # A composed model has no fitted floor: every step's cost is measured work, so every
        # step is above it by definition.
        return max(int(k), 0)

    def saturated(self, n_tokens, t2, ctxsum, n_reqs=0) -> bool:
        """Return whether the workload is above a fitted low-load floor."""
        # Same reasoning as `decode_saturated_steps`. The base class returns False, which would
        # have this model report a step as unsaturated while simultaneously reporting all of its
        # steps saturated: telemetry reads both fields, so they must agree.
        return True

    def _use_closed_form(self, n_d: int, ctxsum: float) -> bool:
        """Return True if the KV depth is deep enough for the closed-form path."""
        if n_d <= 0:
            return False
        return (ctxsum / n_d) >= self._saturation_step_threshold

    def _segment_route(self, n_d: int, ctxsum: float) -> _SegmentHandle:
        """Return a handle that delegates total/steps_within to the right integrator."""
        if self._use_closed_form(n_d, ctxsum):
            F, alpha, beta = self.decode_coeffs(n_d, ctxsum)
            return _ClosedFormHandle(F, alpha, beta)
        return self._integrator(n_d, ctxsum)

    def _integrator(self, n_d: int, ctxsum: float) -> LatticeIntegrator:
        """Build a lattice integrator for one decode segment."""
        batch = max(int(n_d), 1)
        base = float(ctxsum)
        return LatticeIntegrator(
            lambda offset: self._step_seconds(batch, base, offset),
            k_max=_SEGMENT_CAP,
            stride=self._stride,
        )

    def _step_seconds(self, n_d: int, ctxsum: float, offset: int) -> float:
        """Return the cost of the step `offset` steps into a decode segment."""
        # Every request gains one token per step, so the batch's context grows by n_d.
        # `_cached_predict` guards the call, so repeated calls from two integrators
        # with the same (n_d, ctxsum, offset) are free after the first evaluation.
        return self._cached_predict(
            RolloutWorkload(
                phase="decode",
                n_tokens=n_d,
                sum_l2=0.0,
                ctxsum=ctxsum + n_d * offset,
                request_count=n_d,
            )
        )
