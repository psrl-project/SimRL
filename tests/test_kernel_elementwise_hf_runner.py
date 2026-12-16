"""The HF elementwise runner: what it allocates, what it times, and what it writes.

The row and kind contract runs on CPU against the real torch ops with a scripted timer, so it
needs no GPU. One smoke test drives the real CUDA timer and is skipped where CUDA is unavailable.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pq = pytest.importorskip("pyarrow.parquet")

from srl.cost.kernel.database import HfElementwiseQuery, KernelDatabase  # noqa: E402
from srl.cost.kernel.ops.base import op_for  # noqa: E402
from srl.cost.kernel.ops.elementwise_hf import HF_ELEMENTWISE_KINDS  # noqa: E402
from srl.profiler.kernel.config import KernelProfileConfig, MeasurementConfig  # noqa: E402
from srl.profiler.kernel.grid.elementwise_hf import hf_elementwise_points  # noqa: E402
from srl.profiler.kernel.measurements import PerfTableWriter  # noqa: E402
from srl.profiler.kernel.runner.elementwise_hf import HfElementwiseRunner  # noqa: E402
from srl.profiler.kernel.sweep import HfElementwiseSweep  # noqa: E402
from srl.profiler.schema import HardwareDescriptor, ModelDescriptor  # noqa: E402

_PROVENANCE = ("framework", "version", "device", "op_name", "kernel_source")
_SIZES = (16, 64)


def _model() -> ModelDescriptor:
    return ModelDescriptor(
        name="test",
        architecture="Qwen3ForCausalLM",
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        num_query_groups=2,
        extra={"head_dim": 16},
    )


def _config(tmp_path: Path, sweep: HfElementwiseSweep, *, dtype: str = "bf16") -> KernelProfileConfig:
    return KernelProfileConfig(
        model=_model(),
        hardware=HardwareDescriptor(gpu_name="NVIDIA H20", gpu_count=1),
        output_dir=tmp_path,
        experiment_name="hf_elementwise_runner_test",
        tensor_parallel=1,
        measurement=MeasurementConfig(warmup_iterations=0, active_iterations=1, dtype=dtype),
        sweeps={"elementwise_hf": sweep},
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


class _TimerProbe:
    """Records what each timed callable produces, standing in for the CUDA timer."""

    def __init__(self) -> None:
        self.results: list[torch.Tensor] = []
        self.op_names: list[str | None] = []

    def install(self, monkeypatch, *, latency_s: float) -> None:
        probe = self

        def fake_time(self, call, *, op_name=None, cold=False):
            # Two invocations so a callable that mutates its own inputs between iterations
            # is observable, as the CUDA timer calls the same callable many times.
            call()
            probe.results.append(call())
            probe.op_names.append(op_name)
            return latency_s

        monkeypatch.setattr(HfElementwiseRunner, "time", fake_time)


def _run(monkeypatch, tmp_path, sweep, *, dtype="bf16", latency_s=1.0e-5):
    probe = _TimerProbe()
    probe.install(monkeypatch, latency_s=latency_s)
    config = _config(tmp_path, sweep, dtype=dtype)
    paths = HfElementwiseRunner(config.model, config, device="cpu").run(
        writer_factory=_writer_factory(config)
    )
    return probe, paths, config


def _read(path: Path) -> dict[str, list]:
    return pq.read_table(path).to_pydict()


# --- What is timed ---


def test_every_kind_is_timed_through_the_op_that_declares_eager_timing(monkeypatch, tmp_path):
    """The op name selects the timing mode, and this family is not graph-replayed."""
    probe, _, config = _run(monkeypatch, tmp_path, HfElementwiseSweep(n_elements=_SIZES))

    assert set(probe.op_names) == {"elementwise_hf"}
    assert op_for("elementwise_hf").graph_replayed is False
    assert len(probe.op_names) == len(hf_elementwise_points(config.sweep("elementwise_hf")))


def test_the_pointwise_kinds_and_copy_produce_one_operand_and_cat_produces_two(
    monkeypatch, tmp_path
):
    """`n_elements` is one operand, so `cat` returns twice that and the rest return exactly it."""
    sweep = HfElementwiseSweep(n_elements=_SIZES)
    probe, _, config = _run(monkeypatch, tmp_path, sweep)

    points = hf_elementwise_points(config.sweep("elementwise_hf"))
    assert len(probe.results) == len(points)
    for point, result in zip(points, probe.results):
        if point.op_kind == "cat":
            expected = 2 * point.n_elements
        elif point.op_kind == "reduce":
            expected = 1
        else:
            expected = point.n_elements
        assert tuple(result.shape) == (() if point.op_kind == "reduce" else (expected,)), point
        assert result.dtype == torch.bfloat16


def test_each_callable_computes_what_its_kind_names(monkeypatch, tmp_path):
    """A kind that timed the wrong operator would still write a plausible row."""
    captured: list[tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = []

    def fake_time(self, call, *, op_name=None, cold=False):
        captured.append((call().clone(), call.__defaults__))
        return 1.0e-5

    monkeypatch.setattr(HfElementwiseRunner, "time", fake_time)
    sweep = HfElementwiseSweep(n_elements=(32,))
    config = _config(tmp_path, sweep, dtype="fp32")
    HfElementwiseRunner(config.model, config, device="cpu").run(writer_factory=_writer_factory(config))

    points = hf_elementwise_points(sweep)
    assert [p.op_kind for p in points] == list(HF_ELEMENTWISE_KINDS)
    expected = {
        "mul": lambda a, b, out: a * b,
        "add": lambda a, b, out: a + b,
        "copy": lambda a, out: a,
        "cat": lambda a, b: torch.cat((a, b)),
        "reduce": lambda a: torch.sum(a),
        "pow": lambda a, out: torch.pow(a, 2.0),
        "neg": lambda a, out: torch.neg(a),
    }
    for point, (result, operands) in zip(points, captured):
        assert result.dtype == torch.float32
        assert torch.equal(result, expected[point.op_kind](*operands)), point.op_kind


# --- The written table ---


def test_the_table_holds_the_op_columns_and_one_row_per_kind_per_size(monkeypatch, tmp_path):
    sweep = HfElementwiseSweep(n_elements=_SIZES)
    _, paths, config = _run(monkeypatch, tmp_path, sweep)

    assert [path.name for path in paths] == ["elementwise_hf_perf.parquet"]
    table = _read(paths[0])
    assert set(table) == set(op_for("elementwise_hf").table_columns()) | set(_PROVENANCE)
    assert set(table["op_kind"]) == set(HF_ELEMENTWISE_KINDS)
    assert len(HF_ELEMENTWISE_KINDS) == 7
    points = hf_elementwise_points(config.sweep("elementwise_hf"))
    assert list(zip(table["op_kind"], table["n_elements"])) == [
        (p.op_kind, p.n_elements) for p in points
    ]
    assert set(table["op_name"]) == {"elementwise_hf"}


def test_every_latency_is_the_timers_positive_reading(monkeypatch, tmp_path):
    _, (path,), _ = _run(
        monkeypatch, tmp_path, HfElementwiseSweep(n_elements=_SIZES), latency_s=2.5e-5
    )

    assert _read(path)["latency_s"] == pytest.approx([2.5e-5] * (len(_SIZES) * len(HF_ELEMENTWISE_KINDS)))


def test_the_dtype_is_stored_in_the_spelling_the_query_looks_up(monkeypatch, tmp_path):
    """A config that says `bf16` must still match `HfElementwiseQuery.slice_key`."""
    _, (path,), _ = _run(
        monkeypatch, tmp_path, HfElementwiseSweep(n_elements=(16,)), dtype="bf16"
    )

    assert set(_read(path)["dtype"]) == {"bfloat16"}


def test_provenance_names_the_hf_backend_and_the_torch_version(monkeypatch, tmp_path):
    _, (path,), _ = _run(monkeypatch, tmp_path, HfElementwiseSweep(n_elements=(16,)))

    table = _read(path)
    assert set(table["framework"]) == {"hf"}
    assert set(table["version"]) == {torch.__version__}
    assert set(table["kernel_source"]) == {"torch"}


def test_the_table_lands_in_the_backend_directory_the_query_resolves(monkeypatch, tmp_path):
    """Written under `torch` instead, the table would be on disk and unreachable."""
    _, (path,), config = _run(monkeypatch, tmp_path, HfElementwiseSweep(n_elements=(16,)))

    query = HfElementwiseQuery(op_kind="mul", n_elements=16)
    database = KernelDatabase.from_root(config.table_root(), gpu=config.hardware.gpu_name)
    assert database.backends("elementwise_hf") == (query.backend,)
    assert path.parent.parent.name == query.backend


def test_the_allocator_cache_is_emptied_after_every_point(monkeypatch, tmp_path):
    emptied: list[int] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    sweep = HfElementwiseSweep(n_elements=_SIZES)
    _, _, config = _run(monkeypatch, tmp_path, sweep)

    assert len(emptied) == len(hf_elementwise_points(config.sweep("elementwise_hf")))


def test_an_unmeasured_kind_is_refused_rather_than_dropped(monkeypatch, tmp_path):
    """Adding a kind to the op without a measurement must fail, not write a short table."""
    monkeypatch.setattr(
        "srl.profiler.kernel.runner.elementwise_hf.hf_elementwise_points",
        lambda sweep: (
            type("Point", (), {"op_kind": "relu", "n_elements": 16})(),
        ),
    )
    probe = _TimerProbe()
    probe.install(monkeypatch, latency_s=1.0e-5)
    config = _config(tmp_path, HfElementwiseSweep(n_elements=(16,)))

    with pytest.raises(ValueError, match="No measurement is implemented for HF elementwise kind 'relu'"):
        HfElementwiseRunner(config.model, config, device="cpu").run(
            writer_factory=_writer_factory(config)
        )


# --- The real timer ---


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs a CUDA device.")
def test_the_real_timer_returns_a_positive_latency_for_every_kind(tmp_path):
    sweep = HfElementwiseSweep(n_elements=(4096,))
    config = _config(tmp_path, sweep)

    (path,) = HfElementwiseRunner(config.model, config).run(writer_factory=_writer_factory(config))

    table = _read(path)
    assert table["op_kind"] == list(HF_ELEMENTWISE_KINDS)
    assert table["n_elements"] == [4096] * len(HF_ELEMENTWISE_KINDS)
    assert all(latency > 0.0 for latency in table["latency_s"])
