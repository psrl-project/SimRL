"""The HF attention runner: what it builds, what it calls, and what it writes.

The shape and row contract is exercised on CPU against a stand-in `flash_attn` module, so it
runs without a GPU. One smoke test drives the real `flash_attn` kernels and is skipped where
they are unavailable.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pq = pytest.importorskip("pyarrow.parquet")

from srl.cost.kernel.database import HfAttentionQuery, KernelDatabase  # noqa: E402
from srl.cost.kernel.ops.base import op_for  # noqa: E402
from srl.profiler.kernel.config import KernelProfileConfig, MeasurementConfig  # noqa: E402
from srl.profiler.kernel.grid.attention_hf import hf_attention_points  # noqa: E402
from srl.profiler.kernel.measurements import PerfTableWriter  # noqa: E402
from srl.profiler.kernel.runner.attention_hf import HfAttentionRunner  # noqa: E402
from srl.profiler.kernel.sweep import HfAttentionSweep  # noqa: E402
from srl.profiler.schema import (  # noqa: E402
    HardwareDescriptor,
    ModelDescriptor,
    ProfileValidationError,
)

_PROVENANCE = ("framework", "version", "device", "op_name", "kernel_source")
_FAKE_VERSION = "9.9.9"
_HAS_REAL_FLASH_ATTN = importlib.util.find_spec("flash_attn") is not None


def _model(*, head_dim: int) -> ModelDescriptor:
    """Return a GQA model with 32 query heads over 8 KV heads."""
    return ModelDescriptor(
        name="test",
        architecture="Qwen3ForCausalLM",
        num_layers=2,
        hidden_size=4096,
        num_attention_heads=32,
        num_query_groups=8,
        extra={"head_dim": head_dim},
    )


def _config(tmp_path: Path, sweep: HfAttentionSweep, *, head_dim: int, dtype: str = "bf16"):
    return KernelProfileConfig(
        model=_model(head_dim=head_dim),
        hardware=HardwareDescriptor(gpu_name="NVIDIA H20", gpu_count=1),
        output_dir=tmp_path,
        experiment_name="hf_attention_runner_test",
        tensor_parallel=1,
        measurement=MeasurementConfig(warmup_iterations=0, active_iterations=1, dtype=dtype),
        sweeps={"hf_attention_forward": sweep, "hf_attention_backward": sweep},
    )


def _writer_factory(config: KernelProfileConfig):
    def factory(framework: str, version: str, kernel_source: str) -> PerfTableWriter:
        return PerfTableWriter(
            output_root=config.table_root(),
            device=config.hardware.gpu_name,
            framework=framework,
            version=version,
            kernel_source=kernel_source,
        )

    return factory


class _FlashAttnProbe:
    """Records every call the runner makes into the stand-in `flash_attn`."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.backward_calls = 0

    def record(self, entry: str, q, k, v, **extra: object) -> None:
        self.calls.append(
            {
                "entry": entry,
                "q_shape": tuple(q.shape),
                "k_shape": tuple(k.shape),
                "v_shape": tuple(v.shape),
                "dtype": q.dtype,
                "requires_grad": all(t.requires_grad for t in (q, k, v)),
                # Gradients present at call time mean the timed callable did not clear them.
                "grads_clear": all(t.grad is None for t in (q, k, v)),
                **extra,
            }
        )


def _install_fake_flash_attn(monkeypatch, probe: _FlashAttnProbe) -> None:
    """Put a differentiable stand-in `flash_attn` in `sys.modules` for `run` to import."""

    class _Attend(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            ctx.save_for_backward(k, v)
            return q.clone()

        @staticmethod
        def backward(ctx, grad):
            k, v = ctx.saved_tensors
            probe.backward_calls += 1
            return grad, torch.zeros_like(k), torch.zeros_like(v)

    def flash_attn_func(q, k, v, causal=False):
        probe.record("flash_attn_func", q, k, v, causal=causal)
        return _Attend.apply(q, k, v)

    def flash_attn_varlen_func(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal=False
    ):
        probe.record(
            "flash_attn_varlen_func", q, k, v,
            causal=causal,
            cu_seqlens_q=cu_seqlens_q.tolist(),
            cu_seqlens_k=cu_seqlens_k.tolist(),
            cu_dtype=cu_seqlens_q.dtype,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
        )
        return _Attend.apply(q, k, v)

    module = types.ModuleType("flash_attn")
    module.__version__ = _FAKE_VERSION
    module.flash_attn_func = flash_attn_func
    module.flash_attn_varlen_func = flash_attn_varlen_func
    monkeypatch.setitem(sys.modules, "flash_attn", module)


def _script_timing(monkeypatch, *, forward_s: float, combined_s: float) -> None:
    """Replace the CUDA timer with scripted latencies, still invoking each callable twice.

    Two invocations rather than one so a callable that fails to reset its own state between
    iterations is observable. The latency is chosen by the `op_name` the runner passes, which
    also pins that the forward and the combined timing are requested under different ops.
    """

    def fake_time(self, call, *, op_name=None):
        call()
        call()
        return {"hf_attention_forward": forward_s, "hf_attention_backward": combined_s}[op_name]

    monkeypatch.setattr(HfAttentionRunner, "time", fake_time)


def _cpu_runner(config: KernelProfileConfig) -> HfAttentionRunner:
    return HfAttentionRunner(config.model, config, device="cpu")


def _run(monkeypatch, tmp_path, sweep, *, forward_s=1e-4, combined_s=3.5e-4, dtype="bf16"):
    probe = _FlashAttnProbe()
    _install_fake_flash_attn(monkeypatch, probe)
    _script_timing(monkeypatch, forward_s=forward_s, combined_s=combined_s)
    config = _config(tmp_path, sweep, head_dim=8, dtype=dtype)
    paths = _cpu_runner(config).run(writer_factory=_writer_factory(config))
    return probe, paths, config


def _read(path: Path) -> dict[str, list]:
    return pq.read_table(path).to_pydict()


# --- Shapes and entry points ---


def test_bshd_runs_flash_attn_func_on_batched_tensors(monkeypatch, tmp_path):
    """A BSHD batch is `(batch, seq, heads, dim)` with KV heads from the GQA ratio."""
    sweep = HfAttentionSweep(batch_sizes=(2,), seq_lens=(16,), num_heads=(8,), layouts=("bshd",))
    probe, _, _ = _run(monkeypatch, tmp_path, sweep)

    assert probe.calls
    for call in probe.calls:
        assert call["entry"] == "flash_attn_func"
        # 8 query heads over a 32:8 model is 2 KV heads.
        assert call["q_shape"] == (2, 16, 8, 8)
        assert call["k_shape"] == call["v_shape"] == (2, 16, 2, 8)
        assert call["causal"] is True
        assert call["requires_grad"] is True
        assert call["dtype"] == torch.bfloat16
        assert "cu_seqlens_q" not in call


def test_thd_runs_flash_attn_varlen_func_on_one_packed_row(monkeypatch, tmp_path):
    """A THD point is `(seq, heads, dim)` with `cu_seqlens == [0, seq]`, whatever the batch grid."""
    sweep = HfAttentionSweep(batch_sizes=(4,), seq_lens=(16,), num_heads=(8,), layouts=("thd",))
    probe, _, _ = _run(monkeypatch, tmp_path, sweep)

    assert probe.calls
    for call in probe.calls:
        assert call["entry"] == "flash_attn_varlen_func"
        assert call["q_shape"] == (16, 8, 8)
        assert call["k_shape"] == call["v_shape"] == (16, 2, 8)
        assert call["cu_seqlens_q"] == call["cu_seqlens_k"] == [0, 16]
        assert call["cu_dtype"] == torch.int32
        assert call["max_seqlen_q"] == call["max_seqlen_k"] == 16
        assert call["causal"] is True
        assert call["requires_grad"] is True


def test_the_combined_timing_runs_a_backward_from_cleared_gradients(monkeypatch, tmp_path):
    """Only the combined callable does a backward, and it must not accumulate across iterations."""
    sweep = HfAttentionSweep(batch_sizes=(1,), seq_lens=(16,), num_heads=(8,), layouts=("bshd",))
    probe, _, _ = _run(monkeypatch, tmp_path, sweep)

    # One untimed forward, two timed forwards, then two timed forward+backward iterations.
    assert len(probe.calls) == 5
    assert probe.backward_calls == 2
    assert all(call["grads_clear"] for call in probe.calls)


# --- The backward is combined minus forward ---


def test_the_backward_row_is_the_combined_time_minus_the_forward(monkeypatch, tmp_path):
    sweep = HfAttentionSweep(batch_sizes=(1,), seq_lens=(16,), num_heads=(8,), layouts=("bshd",))
    _, (forward_path, backward_path), _ = _run(
        monkeypatch, tmp_path, sweep, forward_s=1e-4, combined_s=3.5e-4
    )

    assert _read(forward_path)["latency_s"] == pytest.approx([1e-4])
    assert _read(backward_path)["latency_s"] == pytest.approx([2.5e-4])


@pytest.mark.parametrize("combined_s", [1e-4, 5e-5])
def test_a_backward_that_is_not_separable_from_the_forward_is_refused(
    monkeypatch, tmp_path, combined_s
):
    """A zero or negative isolated backward is noise, and a table must not record it."""
    sweep = HfAttentionSweep(batch_sizes=(1,), seq_lens=(16,), num_heads=(8,), layouts=("bshd",))
    with pytest.raises(ProfileValidationError, match="not separable"):
        _run(monkeypatch, tmp_path, sweep, forward_s=1e-4, combined_s=combined_s)


# --- The written tables ---


def test_both_tables_hold_the_op_columns_and_one_row_per_grid_point(monkeypatch, tmp_path):
    sweep = HfAttentionSweep(
        batch_sizes=(1, 2), seq_lens=(16, 32), num_heads=(4, 8), layouts=("bshd", "thd")
    )
    _, paths, config = _run(monkeypatch, tmp_path, sweep)
    points = hf_attention_points(config.model, sweep)

    assert [path.name for path in paths] == [
        "hf_attention_forward_perf.parquet",
        "hf_attention_backward_perf.parquet",
    ]
    expected_points = [
        (p.layout, p.num_heads, p.num_kv_heads, p.batch_size, p.seq_len) for p in points
    ]
    for path, op_name in zip(paths, ("hf_attention_forward", "hf_attention_backward")):
        table = _read(path)
        assert set(table) == set(op_for(op_name).table_columns()) | set(_PROVENANCE)
        rows = list(
            zip(
                table["layout"], table["num_heads"], table["num_key_value_heads"],
                table["batch_size"], table["seq_len"],
            )
        )
        assert rows == expected_points
        assert set(table["op_name"]) == {op_name}
        assert all(latency > 0.0 for latency in table["latency_s"])


def test_the_dtype_is_stored_in_the_spelling_the_query_looks_up(monkeypatch, tmp_path):
    """A config that says `bf16` must still match `HfAttentionQuery.slice_key`."""
    sweep = HfAttentionSweep(batch_sizes=(1,), seq_lens=(16,), num_heads=(8,), layouts=("bshd",))
    _, (forward_path, _), _ = _run(monkeypatch, tmp_path, sweep, dtype="bf16")

    assert set(_read(forward_path)["attn_dtype"]) == {"bfloat16"}


def test_provenance_names_the_hf_backend_the_flash_attn_version_and_entry_points(
    monkeypatch, tmp_path
):
    sweep = HfAttentionSweep(batch_sizes=(1,), seq_lens=(16,), num_heads=(8,))
    _, paths, _ = _run(monkeypatch, tmp_path, sweep)

    for path in paths:
        table = _read(path)
        assert set(table["framework"]) == {"hf"}
        assert set(table["version"]) == {_FAKE_VERSION}
        assert set(table["kernel_source"]) == {"flash_attn_func+flash_attn_varlen_func"}


def test_a_single_layout_sweep_names_only_the_entry_point_it_ran(monkeypatch, tmp_path):
    sweep = HfAttentionSweep(batch_sizes=(1,), seq_lens=(16,), num_heads=(8,), layouts=("thd",))
    _, (forward_path, _), _ = _run(monkeypatch, tmp_path, sweep)

    assert set(_read(forward_path)["kernel_source"]) == {"flash_attn_varlen_func"}


def test_the_tables_land_in_the_backend_directory_the_query_resolves(monkeypatch, tmp_path):
    """The writer's framework is the directory `HfAttentionQuery` reads, not the library name.

    Written under `flash_attn` instead, every table would be on disk and unreachable: the
    database lists backends by directory and the query asks for its own default.
    """
    sweep = HfAttentionSweep(batch_sizes=(1,), seq_lens=(16,), num_heads=(8,), layouts=("bshd",))
    _, paths, config = _run(monkeypatch, tmp_path, sweep)

    query = HfAttentionQuery(
        direction="forward", num_heads=8, num_kv_heads=2, head_dim=8, batch_size=1, seq_len=16
    )
    database = KernelDatabase.from_root(config.table_root(), gpu=config.hardware.gpu_name)
    for op_name in ("hf_attention_forward", "hf_attention_backward"):
        assert database.backends(op_name) == (query.backend,)
    assert all(path.parent.parent.name == query.backend for path in paths)


def test_the_allocator_cache_is_emptied_after_every_point(monkeypatch, tmp_path):
    sweep = HfAttentionSweep(
        batch_sizes=(1, 2), seq_lens=(16, 32), num_heads=(4, 8), layouts=("bshd", "thd")
    )
    emptied: list[int] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    _, _, config = _run(monkeypatch, tmp_path, sweep)

    assert len(emptied) == len(hf_attention_points(config.model, sweep))


def test_the_module_imports_without_torch_or_flash_attn():
    """`measure()` imports this module on the cost side, so the GPU stack stays inside `run`."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import srl.profiler.kernel.runner.attention_hf, sys\n"
            "loaded = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'flash_attn'))\n"
            "assert not loaded, 'importing the runner pulled in ' + ', '.join(loaded)\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# --- The real kernels ---


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs a CUDA device.")
@pytest.mark.skipif(not _HAS_REAL_FLASH_ATTN, reason="Needs the flash_attn package.")
def test_the_real_flash_attn_kernels_time_positive_in_both_layouts(tmp_path):
    """One small point per layout through the real `flash_attn`, nothing stubbed."""
    sweep = HfAttentionSweep(
        batch_sizes=(2,), seq_lens=(2048,), num_heads=(8,), layouts=("bshd", "thd")
    )
    config = KernelProfileConfig(
        model=_model(head_dim=128),
        hardware=HardwareDescriptor(gpu_name="NVIDIA H20", gpu_count=1),
        output_dir=tmp_path,
        experiment_name="hf_attention_runner_smoke",
        tensor_parallel=1,
        measurement=MeasurementConfig(warmup_iterations=3, active_iterations=20, dtype="bf16"),
        sweeps={"hf_attention_forward": sweep, "hf_attention_backward": sweep},
    )
    paths = HfAttentionRunner(config.model, config).run(writer_factory=_writer_factory(config))

    for path in paths:
        table = _read(path)
        assert table["layout"] == ["bshd", "thd"]
        assert table["batch_size"] == [2, 1]
        assert all(latency > 0.0 for latency in table["latency_s"])
