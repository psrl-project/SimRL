"""The HF GDN training runner: what it builds, what it calls, and what it writes.

The shape and row contract is exercised on CPU against a stand-in layer, so it runs without a
GPU. One smoke test per implementation drives the real `Qwen3_5GatedDeltaNet` and is skipped
where the GPU stack is unavailable.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pq = pytest.importorskip("pyarrow.parquet")

from srl.cost.kernel.database import GdnTrainingQuery, KernelDatabase  # noqa: E402
from srl.cost.kernel.ops.base import op_for  # noqa: E402
from srl.profiler.kernel.config import KernelProfileConfig, MeasurementConfig  # noqa: E402
from srl.profiler.kernel.grid.gdn_training import gdn_training_points  # noqa: E402
from srl.profiler.kernel.measurements import PerfTableWriter  # noqa: E402
from srl.profiler.kernel.runner.gdn_training import GdnTrainingRunner  # noqa: E402
from srl.profiler.kernel.sweep import GdnTrainingSweep  # noqa: E402
from srl.profiler.schema import (  # noqa: E402
    HardwareDescriptor,
    ModelDescriptor,
    ProfileValidationError,
)

_PROVENANCE = ("framework", "version", "device", "op_name", "kernel_source")
_OPS = ("gdn_training_forward", "gdn_training_backward")
_HIDDEN = 8
_KEY_HEADS, _VALUE_HEADS, _HEAD_DIM = 2, 4, 4
_HAS_FLA = importlib.util.find_spec("fla") is not None and importlib.util.find_spec("causal_conv1d") is not None


def _model(*, key_heads: int = _KEY_HEADS, name: str = "test") -> ModelDescriptor:
    return ModelDescriptor(
        name=name,
        architecture="Qwen3_5ForConditionalGeneration",
        num_layers=4,
        hidden_size=_HIDDEN,
        num_attention_heads=4,
        num_query_groups=2,
        extra={
            "linear_num_key_heads": key_heads,
            "linear_num_value_heads": _VALUE_HEADS,
            "linear_key_head_dim": _HEAD_DIM,
            "linear_value_head_dim": _HEAD_DIM,
        },
    )


def _config(
    tmp_path: Path,
    sweep: GdnTrainingSweep,
    *,
    model: ModelDescriptor | None = None,
    dtype: str = "bf16",
    warmup: int = 0,
    active: int = 1,
) -> KernelProfileConfig:
    return KernelProfileConfig(
        model=model or _model(),
        hardware=HardwareDescriptor(gpu_name="NVIDIA H20", gpu_count=1),
        output_dir=tmp_path,
        experiment_name="gdn_training_runner_test",
        tensor_parallel=1,
        measurement=MeasurementConfig(warmup_iterations=warmup, active_iterations=active, dtype=dtype),
        sweeps={op_name: sweep for op_name in _OPS},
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


class _LayerProbe:
    """Records every call the runner makes into the stand-in layer."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.backward_calls = 0
        self.built_impls: list[str] = []
        self.layers: list[torch.nn.Module] = []


class _FakeGdnLayer(torch.nn.Module):
    """A differentiable stand-in with the real layer's geometry attributes and `forward` call.

    `forward` takes `hidden_states` and nothing else, so a runner that passed a cache or a mask
    would fail here rather than only on the real layer.
    """

    def __init__(self, probe: _LayerProbe, *, key_heads: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.hidden_size = _HIDDEN
        self.num_k_heads = key_heads
        self.num_v_heads = _VALUE_HEADS
        self.head_k_dim = _HEAD_DIM
        self.head_v_dim = _HEAD_DIM
        self.proj = torch.nn.Linear(_HIDDEN, _HIDDEN, bias=False, dtype=dtype)
        self._probe = probe

    def forward(self, hidden_states):
        self._probe.calls.append(
            {
                "shape": tuple(hidden_states.shape),
                "dtype": hidden_states.dtype,
                "requires_grad": hidden_states.requires_grad,
                # Gradients present at call time mean the timed callable did not clear them.
                "grads_clear": hidden_states.grad is None
                and all(parameter.grad is None for parameter in self.parameters()),
            }
        )
        output = self.proj(hidden_states)
        output.register_hook(lambda _: setattr(self._probe, "backward_calls", self._probe.backward_calls + 1))
        return output


def _install_fake_layer(monkeypatch, probe: _LayerProbe, *, key_heads: int = _KEY_HEADS) -> None:
    """Replace the layer construction, which needs a checkpoint and a GPU, with the stand-in."""

    def build(self, gdn_impl, *, dtype):
        probe.built_impls.append(gdn_impl)
        layer = _FakeGdnLayer(probe, key_heads=key_heads, dtype=dtype)
        probe.layers.append(layer)
        return layer

    monkeypatch.setattr(GdnTrainingRunner, "_build_layer", build)


def _script_timing(monkeypatch, *, forward_s: float, combined_s: float) -> None:
    """Replace the CUDA timer with scripted latencies, still invoking each callable twice.

    Two invocations rather than one so a callable that fails to reset its own state between
    iterations is observable. The latency is chosen by the `op_name` the runner passes, which
    also pins that the forward and the combined timing are requested under different ops.
    """

    def fake_time(self, call, *, op_name=None):
        call()
        call()
        return {"gdn_training_forward": forward_s, "gdn_training_backward": combined_s}[op_name]

    monkeypatch.setattr(GdnTrainingRunner, "time", fake_time)


def _run(
    monkeypatch,
    tmp_path,
    sweep,
    *,
    forward_s=1e-4,
    combined_s=3.5e-4,
    dtype="bf16",
    key_heads=_KEY_HEADS,
):
    probe = _LayerProbe()
    _install_fake_layer(monkeypatch, probe, key_heads=key_heads)
    _script_timing(monkeypatch, forward_s=forward_s, combined_s=combined_s)
    config = _config(tmp_path, sweep, dtype=dtype)
    paths = GdnTrainingRunner(config.model, config, device="cpu").run(writer_factory=_writer_factory(config))
    return probe, paths, config


def _read(path: Path) -> dict[str, list]:
    return pq.read_table(path).to_pydict()


# --- Shapes and the layer call ---


def test_the_layer_is_called_on_one_packed_row_with_only_hidden_states(monkeypatch, tmp_path):
    """The input is `(1, total_tokens, hidden)`, bf16 and differentiable, with no cache or mask."""
    sweep = GdnTrainingSweep(total_tokens=(16, 32), gdn_impls=("fla",))
    probe, _, _ = _run(monkeypatch, tmp_path, sweep)

    assert probe.calls
    assert {call["shape"] for call in probe.calls} == {(1, 16, _HIDDEN), (1, 32, _HIDDEN)}
    for call in probe.calls:
        assert call["dtype"] == torch.bfloat16
        assert call["requires_grad"] is True


def test_only_the_combined_timing_runs_a_backward_from_cleared_gradients(monkeypatch, tmp_path):
    """The forward timing builds no gradients, and the combined one must not accumulate them."""
    sweep = GdnTrainingSweep(total_tokens=(16,), gdn_impls=("fla",))
    probe, _, _ = _run(monkeypatch, tmp_path, sweep)

    # One untimed forward, two timed forwards, then two timed forward+backward iterations.
    assert len(probe.calls) == 5
    assert probe.backward_calls == 2
    assert all(call["grads_clear"] for call in probe.calls)


def test_gradients_do_not_leak_from_one_point_to_the_next(monkeypatch, tmp_path):
    """A layer reused across token counts starts every point with no parameter gradients."""
    sweep = GdnTrainingSweep(total_tokens=(16, 32, 64), gdn_impls=("fla",))
    probe, _, _ = _run(monkeypatch, tmp_path, sweep)

    assert len(probe.layers) == 1
    assert all(call["grads_clear"] for call in probe.calls)
    assert all(parameter.grad is None for parameter in probe.layers[0].parameters())


def test_each_implementation_builds_its_layer_once_in_grid_order(monkeypatch, tmp_path):
    """Points are implementation-major, so the pin is applied once per implementation."""
    sweep = GdnTrainingSweep(total_tokens=(16, 32, 64), gdn_impls=("eager", "fla"))
    probe, _, _ = _run(monkeypatch, tmp_path, sweep)

    assert probe.built_impls == ["eager", "fla"]


def test_a_layer_whose_heads_disagree_with_the_grid_is_refused(monkeypatch, tmp_path):
    """A row filed under the wrong slice would be queryable and silently wrong."""
    sweep = GdnTrainingSweep(total_tokens=(16,), gdn_impls=("fla",))
    with pytest.raises(ProfileValidationError, match="wrong slice"):
        _run(monkeypatch, tmp_path, sweep, key_heads=_KEY_HEADS + 1)


# --- The backward is combined minus forward ---


def test_the_backward_row_is_the_combined_time_minus_the_forward(monkeypatch, tmp_path):
    sweep = GdnTrainingSweep(total_tokens=(16,), gdn_impls=("fla",))
    _, (forward_path, backward_path), _ = _run(monkeypatch, tmp_path, sweep, forward_s=1e-4, combined_s=3.5e-4)

    assert _read(forward_path)["latency_s"] == pytest.approx([1e-4])
    assert _read(backward_path)["latency_s"] == pytest.approx([2.5e-4])


@pytest.mark.parametrize("combined_s", [1e-4, 5e-5])
def test_a_backward_that_is_not_separable_from_the_forward_is_refused(monkeypatch, tmp_path, combined_s):
    """A zero or negative isolated backward is noise, and a table must not record it."""
    sweep = GdnTrainingSweep(total_tokens=(16,), gdn_impls=("fla",))
    with pytest.raises(ProfileValidationError, match="not separable"):
        _run(monkeypatch, tmp_path, sweep, forward_s=1e-4, combined_s=combined_s)


# --- The written tables ---


def test_both_tables_hold_the_op_columns_and_one_row_per_grid_point(monkeypatch, tmp_path):
    sweep = GdnTrainingSweep(total_tokens=(16, 32), gdn_impls=("fla", "eager"))
    _, paths, config = _run(monkeypatch, tmp_path, sweep)
    points = gdn_training_points(config.model, sweep)

    assert [path.name for path in paths] == [f"{op_name}_perf.parquet" for op_name in _OPS]
    expected = [
        (p.gdn_impl, p.total_tokens, p.num_key_heads, p.num_value_heads, p.head_dim) for p in points
    ]
    for path, op_name in zip(paths, _OPS):
        table = _read(path)
        assert set(table) == set(op_for(op_name).table_columns()) | set(_PROVENANCE)
        rows = list(
            zip(
                table["gdn_impl"], table["total_tokens"], table["num_key_heads"],
                table["num_value_heads"], table["head_dim"],
            )
        )
        assert rows == expected
        assert set(table["op_name"]) == {op_name}
        assert set(table["chunk_size"]) == {64}
        assert all(latency > 0.0 for latency in table["latency_s"])


def test_both_implementations_survive_in_one_table(monkeypatch, tmp_path):
    """The writer replaces the file per call, so a second writer would erase the first impl."""
    sweep = GdnTrainingSweep(total_tokens=(16,), gdn_impls=("fla", "eager"))
    _, (forward_path, _), _ = _run(monkeypatch, tmp_path, sweep)

    assert sorted(_read(forward_path)["gdn_impl"]) == ["eager", "fla"]


def test_the_dtype_is_stored_in_the_spelling_the_query_looks_up(monkeypatch, tmp_path):
    """A config that says `bf16` must still match `GdnTrainingQuery.slice_key`."""
    sweep = GdnTrainingSweep(total_tokens=(16,), gdn_impls=("fla",))
    _, (forward_path, _), _ = _run(monkeypatch, tmp_path, sweep, dtype="bf16")

    assert set(_read(forward_path)["attn_dtype"]) == {"bfloat16"}


def test_provenance_names_the_hf_backend_the_transformers_version_and_implementations(monkeypatch, tmp_path):
    import transformers

    sweep = GdnTrainingSweep(total_tokens=(16,), gdn_impls=("fla", "eager"))
    _, paths, _ = _run(monkeypatch, tmp_path, sweep)

    for path in paths:
        table = _read(path)
        assert set(table["framework"]) == {"hf"}
        assert set(table["version"]) == {transformers.__version__}
        assert set(table["kernel_source"]) == {"eager+fla"}


def test_the_tables_land_in_the_backend_directory_the_query_resolves(monkeypatch, tmp_path):
    """The writer's framework is the directory `GdnTrainingQuery` reads, not the library name."""
    sweep = GdnTrainingSweep(total_tokens=(16,), gdn_impls=("fla",))
    _, paths, config = _run(monkeypatch, tmp_path, sweep)

    query = GdnTrainingQuery(
        direction="forward",
        num_key_heads=_KEY_HEADS,
        num_value_heads=_VALUE_HEADS,
        head_dim=_HEAD_DIM,
        total_tokens=16,
        gdn_impl="fla",
    )
    database = KernelDatabase.from_root(config.table_root(), gpu=config.hardware.gpu_name)
    for op_name in _OPS:
        assert database.backends(op_name) == (query.backend,)
    assert all(path.parent.parent.name == query.backend for path in paths)


def test_the_allocator_cache_is_emptied_after_every_point(monkeypatch, tmp_path):
    sweep = GdnTrainingSweep(total_tokens=(16, 32), gdn_impls=("fla", "eager"))
    emptied: list[int] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    _, _, config = _run(monkeypatch, tmp_path, sweep)

    # One per point, plus one before each implementation's layer is built.
    assert len(emptied) == len(gdn_training_points(config.model, sweep)) + 2


def test_the_module_imports_without_torch_or_transformers():
    """`measure()` imports this module on the cost side, so the GPU stack stays inside `run`."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import srl.profiler.kernel.runner.gdn_training, sys\n"
            "loaded = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'transformers'))\n"
            "assert not loaded, 'importing the runner pulled in ' + ', '.join(loaded)\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# --- The real layer ---


def _tiny_checkpoint_config(directory: Path) -> ModelDescriptor:
    """Save a small Qwen3.5 config and return the descriptor the profiler would read from it."""
    from transformers import Qwen3_5Config, Qwen3_5TextConfig

    from srl.profiler.hf import load_hf_model_descriptor

    text = Qwen3_5TextConfig(
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=512,
        vocab_size=1000,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
    )
    Qwen3_5Config(text_config=text.to_dict()).save_pretrained(directory)
    return load_hf_model_descriptor(directory)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs a CUDA device.")
@pytest.mark.parametrize(
    "gdn_impl",
    [
        pytest.param("fla", marks=pytest.mark.skipif(not _HAS_FLA, reason="Needs fla and causal_conv1d.")),
        "eager",
    ],
)
def test_the_real_layer_times_positive_through_each_implementation(tmp_path, gdn_impl):
    """One small point per implementation through the real `Qwen3_5GatedDeltaNet`, nothing stubbed."""
    model = _tiny_checkpoint_config(tmp_path / "checkpoint")
    sweep = GdnTrainingSweep(total_tokens=(512,), gdn_impls=(gdn_impl,))
    config = _config(tmp_path, sweep, model=model, warmup=2, active=5)
    runner = GdnTrainingRunner(config.model, config)

    paths = runner.run(writer_factory=_writer_factory(config))

    for path in paths:
        table = _read(path)
        assert table["gdn_impl"] == [gdn_impl]
        assert table["total_tokens"] == [512]
        assert table["num_key_heads"] == [4]
        assert table["num_value_heads"] == [8]
        assert table["head_dim"] == [64]
        assert all(latency > 0.0 for latency in table["latency_s"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs a CUDA device.")
@pytest.mark.skipif(not _HAS_FLA, reason="Needs fla and causal_conv1d.")
def test_the_real_layer_pins_the_requested_implementation(tmp_path):
    """`eager` swaps in the torch fallbacks and `fla` keeps the library kernels."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

    model = _tiny_checkpoint_config(tmp_path / "checkpoint")
    config = _config(tmp_path, GdnTrainingSweep(total_tokens=(512,)), model=model)
    runner = GdnTrainingRunner(config.model, config)

    fla_layer = runner._build_layer("fla", dtype=torch.bfloat16)
    eager_layer = runner._build_layer("eager", dtype=torch.bfloat16)

    assert fla_layer.chunk_gated_delta_rule is not torch_chunk_gated_delta_rule
    assert fla_layer.causal_conv1d_fn is not None
    assert eager_layer.chunk_gated_delta_rule is torch_chunk_gated_delta_rule
    assert eager_layer.causal_conv1d_fn is None
