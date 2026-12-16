"""The HF elementwise family: the `aten` mul, add, copy and cat kernels the FSDP path runs.

Covers the cost-side contract only: the typed query, the op, the sweep and the grid. The GPU
runner has its own tests.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from srl.cost.kernel.database import ElementwiseQuery, HfElementwiseQuery, KernelDatabase
from srl.cost.kernel.hardware import load_gpu_spec
from srl.cost.kernel.interp import KernelCoverageError
from srl.cost.kernel.ops.base import op_for
from srl.cost.kernel.ops.elementwise import ELEMENTWISE_OP
from srl.cost.kernel.ops.elementwise_hf import HF_ELEMENTWISE_KINDS, HF_ELEMENTWISE_OP
from srl.profiler.kernel.config import KernelProfileConfig
from srl.profiler.kernel.grid.elementwise_hf import HfElementwisePoint, hf_elementwise_points
from srl.profiler.kernel.measurements import PerfTableWriter
from srl.profiler.kernel.sweep import HfElementwiseSweep
from srl.profiler.schema import ProfileValidationError

_GPU = "h20"
_N = 1 << 20


def _query(**overrides) -> HfElementwiseQuery:
    fields = dict(op_kind="mul", n_elements=_N)
    fields.update(overrides)
    return HfElementwiseQuery(**fields)


def _sol(op_kind: str = "mul", n_elements: float = float(_N), dtype: str = "bfloat16", floor_s: float = 0.0):
    return HF_ELEMENTWISE_OP.sol(
        load_gpu_spec(_GPU), slice_key=(dtype, op_kind), coords=(n_elements,), floor_s=floor_s
    )


# --- The query ---


def test_the_query_defaults_to_the_hf_backend():
    """The database default is `vllm`, which names no directory for this family."""
    assert _query().backend == "hf"
    assert _query().dtype == "bfloat16"


def test_the_query_names_its_own_op_not_the_vllm_one():
    assert _query().op_name == "elementwise_hf"
    assert ElementwiseQuery(op_kind="rms_norm", n_elements=_N).op_name == "elementwise"


def test_the_query_keys_the_slice_and_coordinates_in_the_op_column_order():
    query = _query(op_kind="cat", dtype="bf16", n_elements=4096)
    assert query.slice_key == ("bfloat16", "cat")
    assert query.coords == (4096.0,)
    assert len(query.slice_key) == len(HF_ELEMENTWISE_OP.slice_columns)
    assert len(query.coords) == len(HF_ELEMENTWISE_OP.axis_columns)


@pytest.mark.parametrize("op_kind", HF_ELEMENTWISE_KINDS)
def test_every_declared_kind_builds_a_query(op_kind):
    assert _query(op_kind=op_kind).slice_key[1] == op_kind


@pytest.mark.parametrize("op_kind", ["rms_norm", "tensor_plumbing", "Mul", "multiply", ""])
def test_the_query_refuses_an_unknown_kind(op_kind):
    """A typo'd kind would silently open a new slice with no measured points."""
    with pytest.raises(KernelCoverageError, match="Unknown HF elementwise op_kind"):
        _query(op_kind=op_kind)


@pytest.mark.parametrize("n_elements", [0, -1])
def test_the_query_refuses_a_non_positive_element_count(n_elements):
    with pytest.raises(KernelCoverageError, match="n_elements must be positive"):
        _query(n_elements=n_elements)


# --- The op ---


def test_the_op_is_registered_in_its_own_family():
    assert op_for("elementwise_hf") is HF_ELEMENTWISE_OP
    assert HF_ELEMENTWISE_OP.name == "elementwise_hf"
    assert HF_ELEMENTWISE_OP.family == "elementwise_hf"


def test_the_family_is_separate_from_the_vllm_elementwise_family():
    """Two sets of kernels must not share a directory, a `floors.json` or a fitted floor."""
    assert HF_ELEMENTWISE_OP.family != ELEMENTWISE_OP.family
    assert op_for("elementwise") is ELEMENTWISE_OP


def test_the_kinds_are_the_seven_aten_operators():
    assert HF_ELEMENTWISE_KINDS == ("mul", "add", "copy", "cat", "reduce", "pow", "neg")


def test_the_table_columns_are_slice_then_axis_then_latency():
    assert HF_ELEMENTWISE_OP.slice_columns == ("dtype", "op_kind")
    assert HF_ELEMENTWISE_OP.axis_columns == ("n_elements",)
    assert HF_ELEMENTWISE_OP.table_columns() == ("dtype", "op_kind", "n_elements", "latency_s")


def test_the_op_fits_a_floor_and_runs_eager():
    """HF training runs no CUDA graphs, so the launch cost is on the critical path."""
    assert HF_ELEMENTWISE_OP.fits_floor is True
    assert HF_ELEMENTWISE_OP.graph_replayed is False


def test_a_table_the_writer_produces_loads_back_through_the_op(tmp_path):
    from srl.cost.kernel.table import KernelTable

    writer = PerfTableWriter(
        output_root=tmp_path,
        device="NVIDIA H20",
        framework="hf",
        version="2.8.0",
        kernel_source="torch",
    )
    rows = [
        {"dtype": "bfloat16", "op_kind": kind, "n_elements": n, "latency_s": 1.0e-5}
        for kind in HF_ELEMENTWISE_KINDS
        for n in (4096, 65536)
    ]
    path = writer.write("elementwise_hf", rows)
    assert path.parent.parent.parent.name == "elementwise_hf"
    assert path.parent.parent.name == "hf"
    assert KernelTable.load(path, HF_ELEMENTWISE_OP).row_count == len(rows)


def test_a_table_is_read_back_at_the_query_through_the_database(tmp_path):
    """The writer, the table loader and `query_hf_elementwise` agree on one schema."""
    writer = PerfTableWriter(
        output_root=tmp_path,
        device="NVIDIA H20",
        framework="hf",
        version="2.8.0",
        kernel_source="torch",
    )
    utilities = {"mul": 0.4, "add": 0.5, "copy": 0.7, "cat": 0.3, "reduce": 0.6, "pow": 0.45, "neg": 0.55}
    # These sizes are above the 5 us fallback floor, so every row's utility is the intended
    # constant rather than the SOL divided by the binding floor.
    sizes = (1 << 24, 1 << 25, 1 << 26)
    rows = [
        {
            "dtype": "bfloat16",
            "op_kind": kind,
            "n_elements": n,
            "latency_s": _sol(kind, float(n)).latency_s / utilities[kind],
        }
        for kind in HF_ELEMENTWISE_KINDS
        for n in sizes
    ]
    writer.write("elementwise_hf", rows)
    database = KernelDatabase.from_root(tmp_path, gpu=_GPU)

    off_grid = (1 << 24) + (1 << 23)
    for kind in HF_ELEMENTWISE_KINDS:
        query = _query(op_kind=kind, n_elements=off_grid)
        assert database.query_hf_elementwise(query) == pytest.approx(
            _sol(kind, float(off_grid)).latency_s / utilities[kind]
        )

    with pytest.raises(KernelCoverageError):
        database.query_hf_elementwise(_query(dtype="float32"))


def test_registration_and_the_query_do_not_import_torch():
    """The cost package prices from parquet and must not pay for the GPU stack."""
    probe = (
        "import sys\n"
        "import srl.cost.kernel.ops\n"
        "from srl.cost.kernel.database import HfElementwiseQuery\n"
        "from srl.cost.kernel.ops.base import op_for\n"
        "from srl.profiler.kernel.grid.elementwise_hf import hf_elementwise_points\n"
        "from srl.profiler.kernel.sweep import HfElementwiseSweep\n"
        "op = op_for('elementwise_hf')\n"
        "op.parse_sweep({'n_elements': [4096]})\n"
        "HfElementwiseQuery(op_kind='cat', n_elements=4096)\n"
        "assert 'torch' not in sys.modules, 'torch was imported.'\n"
        "print('torch-free')\n"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "torch-free" in result.stdout


# --- The roofline ---


def test_sol_has_no_compute_term():
    got = _sol()
    assert got.math_s == 0.0
    assert got.memory_s > 0.0


@pytest.mark.parametrize("op_kind", HF_ELEMENTWISE_KINDS)
def test_sol_scales_linearly_with_element_count(op_kind):
    one = _sol(op_kind, 1.0e6).memory_s
    two = _sol(op_kind, 2.0e6).memory_s
    assert two == pytest.approx(2.0 * one, rel=1e-12)


def test_sol_counts_the_operands_each_kind_touches():
    from srl.cost.kernel.ops.elementwise_hf import HF_ELEMENTWISE_OPERANDS

    spec = load_gpu_spec(_GPU)
    for kind, touches in HF_ELEMENTWISE_OPERANDS.items():
        expected = touches * _N * 2 / spec.memory_bandwidth_bytes_per_s
        assert _sol(kind).memory_s == pytest.approx(expected, rel=1e-12), kind


def test_a_narrower_dtype_moves_fewer_bytes():
    assert _sol(dtype="float32").memory_s == pytest.approx(2.0 * _sol(dtype="bfloat16").memory_s, rel=1e-12)


def test_the_floor_binds_at_a_tiny_element_count_and_not_at_a_large_one():
    assert _sol(n_elements=64.0, floor_s=4.5e-6).latency_s == pytest.approx(4.5e-6, rel=1e-12)
    large = _sol(n_elements=1.0e9, floor_s=4.5e-6)
    assert large.latency_s == pytest.approx(large.memory_s, rel=1e-12)
    assert large.latency_s > 4.5e-6


def test_sol_refuses_a_non_positive_element_count():
    with pytest.raises(ValueError, match="n_elements"):
        _sol(n_elements=0.0)


def test_sol_refuses_an_unknown_kind():
    with pytest.raises(ValueError, match="rms_norm"):
        _sol("rms_norm")


# --- The sweep ---


def test_the_sweep_parses_the_element_grid():
    sweep = HF_ELEMENTWISE_OP.parse_sweep({"n_elements": [4096, 16384, 65536]})
    assert isinstance(sweep, HfElementwiseSweep)
    assert sweep.n_elements == (4096, 16384, 65536)


@pytest.mark.parametrize("grid", [[], [4096, 0], [4096, -1]])
def test_the_sweep_refuses_an_empty_or_non_positive_grid(grid):
    with pytest.raises(ProfileValidationError, match="elementwise_hf.n_elements"):
        HfElementwiseSweep.from_dict({"n_elements": grid})


def test_a_kernel_profile_config_carries_the_family_subtree(tmp_path):
    from pathlib import Path

    model = Path("tests/fixtures/hf/qwen3_8b").resolve()
    config = KernelProfileConfig.from_dict(
        {
            "model": str(model),
            "hardware": {"gpu_name": "H20", "gpu_count": 1, "gpu_memory_mib": 97871},
            "elementwise_hf": {"n_elements": [4096, 65536]},
        },
        base_dir=tmp_path,
    )
    assert config.sweep("elementwise_hf").n_elements == (4096, 65536)


def test_a_config_without_the_block_names_the_family_when_asked_for_it(tmp_path):
    from pathlib import Path

    model = Path("tests/fixtures/hf/qwen3_8b").resolve()
    config = KernelProfileConfig.from_dict(
        {"model": str(model), "hardware": {"gpu_name": "H20", "gpu_count": 1, "gpu_memory_mib": 97871}},
        base_dir=tmp_path,
    )
    with pytest.raises(ProfileValidationError, match="elementwise_hf"):
        config.sweep("elementwise_hf")


# --- The grid ---


def test_the_grid_covers_every_kind_at_every_element_count():
    sweep = HfElementwiseSweep(n_elements=(4096, 65536, 1048576))
    points = hf_elementwise_points(sweep)
    assert len(points) == len(HF_ELEMENTWISE_KINDS) * 3
    assert len(set(points)) == len(points)
    assert {point.op_kind for point in points} == set(HF_ELEMENTWISE_KINDS)
    assert {point.n_elements for point in points} == {4096, 65536, 1048576}


def test_the_grid_is_element_major_then_kind_order():
    points = hf_elementwise_points(HfElementwiseSweep(n_elements=(8, 16)))
    assert points == tuple(
        HfElementwisePoint(op_kind=kind, n_elements=n) for n in (8, 16) for kind in HF_ELEMENTWISE_KINDS
    )


def test_a_grid_point_unpacks_as_a_kind_and_size_pair():
    (point, *_) = hf_elementwise_points(HfElementwiseSweep(n_elements=(4096,)))
    op_kind, n_elements = point
    assert (op_kind, n_elements) == ("mul", 4096)


def test_every_grid_point_builds_a_valid_query():
    for op_kind, n_elements in hf_elementwise_points(HfElementwiseSweep(n_elements=(4096, 1 << 24))):
        query = HfElementwiseQuery(op_kind=op_kind, n_elements=n_elements)
        assert query.coords == (float(n_elements),)
