"""A composed step prices its collective from the table the engine's execution mode implies.

The `vllm_graph` table exists because a pure decode step replays a captured CUDA graph and
should not pay per-call dispatch. Against the TP2 baseline, reading it prices decode at
12.5% MRE (median predicted/measured 0.88) while the eager `vllm` table prices it at 3.4%:
the graph rows are 0.28-0.47x the eager ones at decode message sizes, i.e. they remove
roughly three times the dispatch the step actually saves. These tests pin the current choice
and the measurement behind it, so the experiment that would flip it starts from the numbers.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KERNEL_ROOT = ROOT / "outputs/profile/qwen35_4b/kernel_tp2/kernel"
MODEL = Path("/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3.5-4B")
GRAPH_DIR = KERNEL_ROOT / "h20/collective/vllm_graph"

pytestmark = pytest.mark.skipif(
    not (KERNEL_ROOT.is_dir() and MODEL.is_dir() and GRAPH_DIR.is_dir()),
    reason="Needs Qwen3.5-4B TP2 kernel tables with the graph-timed collective table.",
)


@pytest.fixture(scope="module")
def model():
    from srl.cost.kernel.database import KernelDatabase
    from srl.cost.kernel.model_ops import ModelOps
    from srl.cost.rollout.composed import ComposedRollout

    db = KernelDatabase.from_root(str(KERNEL_ROOT), gpu="h20")
    ops = ModelOps.from_checkpoint(str(MODEL), tensor_parallel=2)
    return ComposedRollout(db, ops, tensor_parallel=2, prefill_attention="chunk_work")


def test_a_decode_step_reads_the_eager_collective_table_by_default(model) -> None:
    """The graph table is a construction choice, and the default stays eager."""
    assert model._decode_comm_backend is None
    # The graph rows are still cheaper in isolation; that is exactly why reading them was
    # tempting, and why the end-to-end number rather than the table decides.
    def comm_sum(backend):
        return sum(
            multiplier * model._database.query_comm(query)
            for query, multiplier in model._ops.comm_queries(8, backend=backend)
        )

    assert comm_sum("vllm_graph") < comm_sum(None)


def test_the_graph_table_is_reachable_through_the_constructor() -> None:
    """The decode collective table reaches the price, and is bound at construction.

    A model that switched tables after pricing anything would keep serving the old value out
    of its own memo, because neither the term memo nor the predict cache is keyed on the
    backend. Binding it at construction is what makes the switch observable.
    """
    from srl.cost.kernel.database import KernelDatabase
    from srl.cost.kernel.model_ops import ModelOps
    from srl.cost.rollout.composed import ComposedRollout

    db = KernelDatabase.from_root(str(KERNEL_ROOT), gpu="h20")
    ops = ModelOps.from_checkpoint(str(MODEL), tensor_parallel=2)
    eager = ComposedRollout(db, ops, tensor_parallel=2, prefill_attention="chunk_work")
    graph = ComposedRollout(
        db,
        ops,
        tensor_parallel=2,
        prefill_attention="chunk_work",
        decode_comm_backend="vllm_graph",
    )
    assert graph._decode_comm_backend == "vllm_graph"
    assert graph.step_time(8, 0.0, 8 * 9000, 8) < eager.step_time(8, 0.0, 8 * 9000, 8)


def test_the_phase_still_keys_the_memo_even_when_both_read_one_table(model) -> None:
    """A future switch must not serve a prefill value to a decode step from the memo."""
    eager = model._gemm_comm_sum(8, 8, False)
    graph = model._gemm_comm_sum(8, 8, True)
    assert model._gemm_comm_sum(8, 8, False) == eager
    assert model._gemm_comm_sum(8, 8, True) == graph
    # With the eager backend selected for both phases the values agree, but they are
    # distinct cache entries.
    assert eager == graph
    assert (8, 8, False) in model._gemm_comm_memo
    assert (8, 8, True) in model._gemm_comm_memo


def test_predict_uses_the_phase(model) -> None:
    """`predict` picks the table from the workload's phase, not from a caller's flag."""
    from srl.cost.rollout.base import RolloutWorkload

    decode = RolloutWorkload.from_step(8, 0.0, 8 * 9000, 8)
    prefill = RolloutWorkload.from_step(2048, 2048.0**2, 0.0, 1, prefill_ctx=2048.0, prefill_reqs=1)
    assert model.predict(decode) == model.step_time(8, 0.0, 8 * 9000, 8)
    assert model.predict(prefill) == model.step_time(2048, 2048.0**2, 0.0, 1, 2048.0, 2048.0 * 1024, 1)
    # A decode step at the same token count as a prefill must not inherit its collective.
    same = RolloutWorkload.from_step(2048, 0.0, 8 * 9000, 8)
    assert model.predict(same) < model.predict(prefill)
