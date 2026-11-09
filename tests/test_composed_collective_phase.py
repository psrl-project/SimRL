"""A composed step prices its collective from the table the engine's execution mode implies."""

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


def test_a_decode_step_reads_the_graph_timed_collective_table(model) -> None:
    """Decode replays a FULL graph, so its collective is cheaper than the eager table's."""
    assert model._decode_comm_backend == "vllm_graph"
    eager = model._gemm_comm_sum(8, 8, False)
    graph = model._gemm_comm_sum(8, 8, True)
    assert graph < eager


def test_the_two_phases_do_not_share_a_memo_entry(model) -> None:
    """The same (tokens, requests) prices differently in a prefill and a decode step."""
    eager = model._gemm_comm_sum(8, 8, False)
    graph = model._gemm_comm_sum(8, 8, True)
    assert model._gemm_comm_sum(8, 8, False) == eager
    assert model._gemm_comm_sum(8, 8, True) == graph
    assert eager != graph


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
