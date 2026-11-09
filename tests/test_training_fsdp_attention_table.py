"""FSDP attention queries priced from a table in the schema the HF attention runner writes.

The cost-side query, the runner and the FSDP inventory each have their own tests. This file pins
the seams between them without a GPU: a query that `FsdpTrainingOps` emits must find the table the
runner wrote, in the `hf` backend directory, and an uncovered slice must be refused rather than
priced from a neighbour.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from srl.cost.kernel.database import HfAttentionQuery, KernelDatabase
from srl.cost.kernel.hardware import load_gpu_spec
from srl.cost.kernel.interp import KernelCoverageError
from srl.cost.kernel.ops.base import op_for
from srl.cost.kernel.sol import FALLBACK_FLOORS_S
from srl.cost.training.fsdp_ops import FsdpTrainingOps
from srl.profiler.kernel.config import KernelProfileConfig, MeasurementConfig
from srl.profiler.kernel.grid.attention_hf import HfAttentionPoint, hf_attention_points
from srl.profiler.kernel.measurements import PerfTableWriter
from srl.profiler.kernel.runner.attention_hf import HfAttentionRunner
from srl.profiler.kernel.sweep import HfAttentionSweep
from srl.profiler.schema import HardwareDescriptor, ModelDescriptor

_MODEL = ModelDescriptor(
    name="fsdp-hf-seam",
    architecture="Qwen3ForCausalLM",
    num_layers=2,
    hidden_size=4096,
    num_attention_heads=32,
    num_query_groups=8,
    parameter_count=1_000_000,
    extra={"head_dim": 128, "intermediate_size": 12288, "vocab_size": 1024, "qk_layernorm": True},
)
_GPU = "h20"
_DEVICE = "NVIDIA H20"
_VERSION = "2.8.3"
_KERNEL_SOURCE = "flash_attn_func+flash_attn_varlen_func"
_DIRECTIONS = ("forward", "backward")
_UTILITY = 0.4
# Every point sits well above the dispatch floor at 32 heads, so the roofline decides the price.
_SWEEP = HfAttentionSweep(batch_sizes=(1, 2, 4, 8), seq_lens=(2048, 4096, 8192, 16384), num_heads=(16, 32))


def _sol_s(op_name: str, slice_key: tuple, coords: tuple[float, ...]) -> float:
    """Return the roofline latency the database divides by utility, floor included."""
    return op_for(op_name).sol(
        load_gpu_spec(_GPU),
        slice_key=slice_key,
        coords=coords,
        floor_s=FALLBACK_FLOORS_S["hf"][op_name],
    ).latency_s


def _expected_s(query: HfAttentionQuery, utility: float = _UTILITY) -> float:
    """Return the latency a table with constant `utility` must give `query`."""
    return _sol_s(query.op_name, query.slice_key, query.coords) / utility


def _write_tables(
    root: Path,
    *,
    framework: str = "hf",
    utility: Callable[[HfAttentionPoint], float] = lambda point: _UTILITY,
    sweep: HfAttentionSweep = _SWEEP,
) -> None:
    """Write both directions of a synthetic table whose utility is `utility(point)` at every point."""
    writer = PerfTableWriter(
        output_root=root,
        device=_DEVICE,
        framework=framework,
        version=_VERSION,
        kernel_source=_KERNEL_SOURCE,
    )
    points = hf_attention_points(_MODEL, sweep)
    for direction in _DIRECTIONS:
        op_name = f"hf_attention_{direction}"
        columns = op_for(op_name).slice_columns + op_for(op_name).axis_columns
        rows = []
        for point in points:
            slice_key = (point.num_kv_heads, point.head_dim, "bfloat16", point.layout)
            axes = (point.num_heads, point.batch_size, point.seq_len)
            row = dict(zip(columns, slice_key + axes))
            row["latency_s"] = _sol_s(op_name, slice_key, tuple(float(axis) for axis in axes)) / utility(point)
            rows.append(row)
        writer.write(op_name, rows)


def _fsdp_queries(layout: str, lengths: tuple[int, ...], direction: str) -> tuple[tuple[HfAttentionQuery, int], ...]:
    """Return the attention queries FSDP block 0 emits for one microbatch."""
    return FsdpTrainingOps(_MODEL, layout=layout).attention_queries(0, lengths, direction)


@pytest.fixture(scope="module")
def database(tmp_path_factory) -> KernelDatabase:
    root = tmp_path_factory.mktemp("hf_attention_seam")
    _write_tables(root)
    return KernelDatabase.from_root(root, gpu=_GPU)


# --- Pricing the queries FSDP emits ---


@pytest.mark.parametrize("direction", _DIRECTIONS)
def test_thd_queries_are_priced_per_sequence_from_the_table(database, direction):
    queries = _fsdp_queries("thd", (2048, 3000, 4096, 4096), direction)

    assert [(query.batch_size, query.seq_len, repeats) for query, repeats in queries] == [
        (1, 2048, 1),
        (1, 3000, 1),
        (1, 4096, 2),
    ]
    latencies = [database.query_hf_attention(query) for query, _ in queries]
    assert all(latency > 0.0 for latency in latencies)
    for (query, _), latency in zip(queries, latencies):
        assert latency == pytest.approx(_expected_s(query))
    # A longer sequence is priced higher, so the table is read at the query's own length.
    assert latencies == sorted(latencies)
    assert len(set(latencies)) == len(latencies)


@pytest.mark.parametrize("direction", _DIRECTIONS)
def test_bshd_queries_are_priced_as_one_padded_batch_from_the_table(database, direction):
    queries = _fsdp_queries("bshd", (2048, 3000, 4096), direction)

    ((query, repeats),) = queries
    assert (query.layout, query.batch_size, query.seq_len, repeats) == ("bshd", 3, 4096, 1)
    latency = database.query_hf_attention(query)
    assert latency > 0.0
    # Batch 3 sits between the swept 2 and 4, and the padded length is the longest row.
    assert latency == pytest.approx(_expected_s(query))


def test_the_backward_is_priced_above_the_forward_for_the_same_call(database):
    forward = _fsdp_queries("thd", (4096,), "forward")[0][0]
    backward = _fsdp_queries("thd", (4096,), "backward")[0][0]

    assert database.query_hf_attention(backward) > database.query_hf_attention(forward)


# --- The backend directory ---


def _run_runner(monkeypatch, tmp_path: Path) -> KernelProfileConfig:
    """Run the real HF attention runner on CPU against a stand-in `flash_attn`, and return its config."""
    torch = pytest.importorskip("torch")

    class _Attend(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            ctx.save_for_backward(k, v)
            return q.clone()

        @staticmethod
        def backward(ctx, grad):
            k, v = ctx.saved_tensors
            return grad, torch.zeros_like(k), torch.zeros_like(v)

    flash_attn = types.ModuleType("flash_attn")
    flash_attn.__version__ = "9.9.9"
    flash_attn.flash_attn_func = lambda q, k, v, causal=False: _Attend.apply(q, k, v)
    flash_attn.flash_attn_varlen_func = (
        lambda q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal=False: _Attend.apply(q, k, v)
    )
    monkeypatch.setitem(sys.modules, "flash_attn", flash_attn)

    def scripted_time(self, call, *, op_name=None):
        call()
        return {"hf_attention_forward": 1e-4, "hf_attention_backward": 3.5e-4}[op_name]

    monkeypatch.setattr(HfAttentionRunner, "time", scripted_time)

    sweep = HfAttentionSweep(batch_sizes=(1, 2), seq_lens=(128, 256), num_heads=(32,))
    config = KernelProfileConfig(
        model=_MODEL,
        hardware=HardwareDescriptor(gpu_name=_DEVICE, gpu_count=1),
        output_dir=tmp_path,
        experiment_name="fsdp_hf_attention_seam",
        tensor_parallel=1,
        measurement=MeasurementConfig(warmup_iterations=0, active_iterations=1, dtype="bf16"),
        sweeps={"hf_attention_forward": sweep, "hf_attention_backward": sweep},
    )
    HfAttentionRunner(_MODEL, config, device="cpu").run(
        writer_factory=lambda framework, version, kernel_source: PerfTableWriter(
            output_root=config.table_root(),
            device=config.hardware.gpu_name,
            framework=framework,
            version=version,
            kernel_source=kernel_source,
        )
    )
    return config


def test_the_fsdp_query_backend_is_the_directory_the_runner_writes(monkeypatch, tmp_path):
    """The runner's tables are priced by FSDP queries with no backend override and no `flash_attn` directory."""
    config = _run_runner(monkeypatch, tmp_path)
    family_dir = config.table_root() / _GPU / "attention_hf"
    database = KernelDatabase.from_root(config.table_root(), gpu=_GPU)

    assert sorted(path.name for path in family_dir.iterdir()) == ["hf"]
    assert (family_dir / "hf" / "9.9.9").is_dir()
    thd = _fsdp_queries("thd", (128, 256), "forward") + _fsdp_queries("thd", (128, 256), "backward")
    bshd = _fsdp_queries("bshd", (256, 256), "forward") + _fsdp_queries("bshd", (256, 256), "backward")
    for query, _ in thd + bshd:
        assert query.backend == "hf"
        assert database.backends(query.op_name) == ("hf",)
        # The scripted timing is 1e-4 forward and 3.5e-4 combined, so the isolated backward is 2.5e-4.
        measured_s = 1e-4 if query.direction == "forward" else 2.5e-4
        assert database.query_hf_attention(query) == pytest.approx(measured_s)


def test_a_flash_attn_named_directory_is_not_consulted(tmp_path):
    _write_tables(tmp_path, framework="flash_attn")
    database = KernelDatabase.from_root(tmp_path, gpu=_GPU)
    (query, _), = _fsdp_queries("thd", (4096,), "forward")

    assert database.backends(query.op_name) == ("flash_attn",)
    with pytest.raises(KernelCoverageError, match="backend 'hf'"):
        database.query_hf_attention(query)


# --- Coverage limits ---


@pytest.mark.parametrize(
    "override",
    [{"num_kv_heads": 2}, {"head_dim": 64}, {"attn_dtype": "float16"}],
    ids=["kv-heads", "head-dim", "dtype"],
)
def test_a_query_with_an_absent_slice_raises_instead_of_borrowing_a_neighbour(database, override):
    (query, _), = _fsdp_queries("thd", (4096,), "forward")

    with pytest.raises(KernelCoverageError, match="No hf_attention_forward rows for slice"):
        database.query_hf_attention(replace(query, **override))


def test_a_layout_that_was_not_swept_is_refused_not_read_from_the_other_layout(tmp_path):
    _write_tables(tmp_path, sweep=replace(_SWEEP, layouts=("thd",)))
    database = KernelDatabase.from_root(tmp_path, gpu=_GPU)
    (bshd, _), = _fsdp_queries("bshd", (4096,), "forward")
    (thd, _), = _fsdp_queries("thd", (4096,), "forward")

    assert database.query_hf_attention(thd) > 0.0
    with pytest.raises(KernelCoverageError, match="No hf_attention_forward rows for slice"):
        database.query_hf_attention(bshd)


@pytest.mark.parametrize("direction", _DIRECTIONS)
@pytest.mark.parametrize(
    ("layout", "lengths", "override", "sign"),
    [
        pytest.param("thd", (16384,), {"seq_len": 65536}, 1, id="thd-seq-above"),
        pytest.param("thd", (2048,), {"seq_len": 1024}, -1, id="thd-seq-below"),
        pytest.param("bshd", (4096,) * 8, {"batch_size": 32}, 1, id="bshd-batch-above"),
    ],
)
def test_a_coordinate_beyond_the_grid_is_priced_from_the_roofline_not_refused(
    database, layout, lengths, override, sign, direction
):
    (edge, _), = _fsdp_queries(layout, lengths, direction)
    beyond = replace(edge, **override)

    latency = database.query_hf_attention(beyond)

    assert latency == pytest.approx(_expected_s(beyond))
    # The roofline carries the growth, so the price keeps moving past the last measured point.
    assert (latency - database.query_hf_attention(edge)) * sign > 0.0


def test_beyond_the_grid_the_utility_stays_within_the_nearest_measured_sites(tmp_path):
    """Utility rises with length here, so an extrapolating surface would leave the measured range."""
    utility_by_seq = {2048: 0.2, 4096: 0.3, 8192: 0.45, 16384: 0.6}
    _write_tables(tmp_path, utility=lambda point: utility_by_seq[point.seq_len])
    database = KernelDatabase.from_root(tmp_path, gpu=_GPU)
    (longest, _), = _fsdp_queries("thd", (65536,), "forward")
    (shortest, _), = _fsdp_queries("thd", (1024,), "forward")

    longest_utility = _expected_s(longest, 1.0) / database.query_hf_attention(longest)
    shortest_utility = _expected_s(shortest, 1.0) / database.query_hf_attention(shortest)

    assert utility_by_seq[8192] <= longest_utility <= utility_by_seq[16384]
    assert utility_by_seq[2048] <= shortest_utility <= utility_by_seq[4096]
