"""Kernel classification and per-family totals shared by the training adapters.

The helpers read a profiler's event list, so a fake trace exposing `events()` exercises
them without a GPU.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from srl.profiler.adapters.base import trace
from srl.profiler.adapters.base.trace import KERNEL_CATEGORIES, categorize_kernel, kernel_totals

_CUDA = torch.autograd.DeviceType.CUDA
_CPU = torch.autograd.DeviceType.CPU


def _event(name: str, device_us: float, *, device_type=_CUDA):
    return SimpleNamespace(name=name, self_device_time_total=device_us, device_type=device_type)


class _FakeTrace:
    def __init__(self, events):
        self._events = events

    def events(self):
        return self._events


def test_categorize_kernel_maps_known_families():
    assert categorize_kernel("flash_fwd_kernel") == "attention"
    assert categorize_kernel("cutlass_80_tensorop_gemm") == "gemm"
    assert categorize_kernel("nvjet_tst_128x256") == "gemm"
    assert categorize_kernel("ncclDevKernel_AllGather_RING_LL") == "collective"
    assert categorize_kernel("multi_tensor_adam_kernel") == "optimizer"
    assert categorize_kernel("rms_norm_kernel") == "elementwise"
    assert categorize_kernel("cross_entropy_fwd") == "loss"


def test_categorize_kernel_is_case_insensitive():
    assert categorize_kernel("FLASH_FWD_KERNEL") == "attention"
    assert categorize_kernel("RmsNorm") == "elementwise"


def test_categorize_kernel_first_match_wins():
    # A flash kernel built on cutlass must be charged to attention, not to gemm.
    assert categorize_kernel("cutlass_flash_fwd") == "attention"


def test_categorize_kernel_returns_none_for_an_unknown_name():
    assert categorize_kernel("void at::native::index_elementwise_kernel") is None


def test_kernel_categories_have_no_duplicate_pattern():
    patterns = [pattern.lower() for pattern, _ in KERNEL_CATEGORIES]
    assert len(patterns) == len(set(patterns))


def test_kernel_totals_groups_cuda_kernels_by_family():
    fake = _FakeTrace(
        [
            _event("flash_fwd_kernel", 2_000_000),
            _event("flash_bwd_kernel", 1_000_000),
            _event("cutlass_gemm", 4_000_000),
            _event("cutlass_gemm", 1_000_000),
            _event("ncclDevKernel_ReduceScatter_Sum", 500_000),
        ]
    )
    totals = kernel_totals(fake)
    assert totals["by_family_s"] == pytest.approx(
        {"attention": 3.0, "gemm": 5.0, "collective": 0.5}
    )
    assert totals["total_device_s"] == pytest.approx(8.5)
    assert totals["distinct_kernels"] == 4
    assert totals["unmatched"] == []


def test_kernel_totals_ignores_cpu_side_events():
    # The CPU op that launched a kernel carries the kernel's device time too.
    fake = _FakeTrace(
        [
            _event("nccl:all_gather", 3_000_000, device_type=_CPU),
            _event("ncclDevKernel_AllGather_RING_LL", 3_000_000),
        ]
    )
    totals = kernel_totals(fake)
    assert totals["by_family_s"] == pytest.approx({"collective": 3.0})
    assert totals["total_device_s"] == pytest.approx(3.0)
    assert totals["distinct_kernels"] == 1


def test_kernel_totals_skips_events_without_device_time():
    fake = _FakeTrace([_event("cutlass_gemm", 0), _event("cutlass_gemm", None)])
    totals = kernel_totals(fake)
    assert totals["total_device_s"] == 0.0
    assert totals["distinct_kernels"] == 0


def test_kernel_totals_lists_unmatched_kernels_by_descending_time():
    fake = _FakeTrace(
        [
            _event("mystery_small", 1_000_000),
            _event("mystery_big", 5_000_000),
            _event("mystery_big", 1_000_000),
            _event("cutlass_gemm", 2_000_000),
        ]
    )
    totals = kernel_totals(fake)
    assert totals["unmatched"] == [
        ["mystery_big", pytest.approx(6.0), 2],
        ["mystery_small", pytest.approx(1.0), 1],
    ]
    assert totals["by_family_s"]["unmatched"] == pytest.approx(7.0)
    assert totals["total_device_s"] == pytest.approx(9.0)


def test_kernel_totals_top_kernels_are_ranked_by_time():
    fake = _FakeTrace(
        [
            _event("cutlass_small", 1_000_000),
            _event("cutlass_big", 9_000_000),
        ]
    )
    names = [entry[0] for entry in kernel_totals(fake)["top_kernels"]]
    assert names == ["cutlass_big", "cutlass_small"]


def test_kernel_totals_by_family_is_sorted_for_stable_json():
    fake = _FakeTrace([_event("cutlass_gemm", 1), _event("flash_fwd", 1), _event("nccl_x", 1)])
    assert list(kernel_totals(fake)["by_family_s"]) == ["attention", "collective", "gemm"]


def test_trace_module_imports_torch_only_inside_kernel_totals():
    tree = ast.parse(Path(trace.__file__).read_text(encoding="utf-8"))
    module_level = [
        node
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    imported = {
        alias.name.split(".")[0]
        for node in module_level
        for alias in (node.names if isinstance(node, ast.Import) else [])
    } | {
        (node.module or "").split(".")[0]
        for node in module_level
        if isinstance(node, ast.ImportFrom)
    }
    assert "torch" not in imported


def test_megatron_measure_keeps_its_private_aliases():
    measure = pytest.importorskip("srl.profiler.adapters.megatron.measure")
    assert measure._KERNEL_CATEGORIES is KERNEL_CATEGORIES
    assert measure._categorize_kernel is categorize_kernel
    assert measure._kernel_totals is kernel_totals


def test_cpu_totals_rank_host_self_time_and_ignore_device_events():
    """The host gap is invisible to `kernel_totals`, so the CPU side needs its own summary."""
    from types import SimpleNamespace

    from srl.profiler.adapters.base.trace import cpu_totals

    fake = _FakeTrace(
        [
            SimpleNamespace(name="aten::linear", self_cpu_time_total=2_000_000, device_type=_CPU),
            SimpleNamespace(name="aten::linear", self_cpu_time_total=1_000_000, device_type=_CPU),
            SimpleNamespace(name="aten::mul", self_cpu_time_total=500_000, device_type=_CPU),
            SimpleNamespace(name="flash_fwd_kernel", self_cpu_time_total=9_000_000, device_type=_CUDA),
        ]
    )
    totals = cpu_totals(fake)
    assert totals["total_cpu_s"] == pytest.approx(3.5)
    assert totals["distinct_ops"] == 2
    assert totals["top_ops"][0][0] == "aten::linear"
    assert totals["top_ops"][0][1] == pytest.approx(3.0)
    assert totals["top_ops"][0][2] == 2


def test_sync_stacks_group_host_wait_time_by_call_site():
    """`cpu_totals` names the wait; this names what waits, which decides whether it is modelable."""
    from types import SimpleNamespace

    from srl.profiler.adapters.base.trace import sync_stack_totals

    class _AveragedTrace:
        def key_averages(self, group_by_stack_n=0):
            assert group_by_stack_n > 0
            return [
                SimpleNamespace(
                    key="cudaStreamSynchronize",
                    stack=["train.py:40 in step", "fsdp.py:90 in unshard"],
                    self_cpu_time_total=2_000_000,
                    count=4,
                ),
                SimpleNamespace(
                    key="cudaDeviceSynchronize",
                    stack=["train.py:80 in main"],
                    self_cpu_time_total=500_000,
                    count=1,
                ),
                SimpleNamespace(
                    key="aten::linear",
                    stack=["model.py:10 in forward"],
                    self_cpu_time_total=9_000_000,
                    count=100,
                ),
            ]

    totals = sync_stack_totals(_AveragedTrace())
    assert totals["total_sync_s"] == pytest.approx(2.5)
    assert totals["top_sync_stacks"][0] == [
        "fsdp.py:90 in unshard <- train.py:40 in step",
        pytest.approx(2.0),
        4,
    ]


def test_sync_neighbours_names_the_ops_around_each_device_wait():
    """The runtime call carries no Python stack, so its neighbours are the evidence."""
    from types import SimpleNamespace

    from srl.profiler.adapters.base.trace import sync_neighbours

    def event(name, start, cpu_us=0.0):
        return SimpleNamespace(
            name=name,
            device_type=_CPU,
            time_range=SimpleNamespace(start=start),
            self_cpu_time_total=cpu_us,
        )

    trace = _FakeTrace(
        [
            event("aten::item", 1),
            event("cudaStreamSynchronize", 2, 1_000_000),
            event("aten::copy_", 3),
            event("aten::linear", 4),
            event("cudaDeviceSynchronize", 5, 500_000),
            event("aten::mm", 6),
        ]
    )
    totals = sync_neighbours(trace)
    assert totals["total_sync_s"] == pytest.approx(1.5)
    assert totals["top_neighbours"][0] == [
        "aten::item -> aten::copy_",
        pytest.approx(1.0),
        1,
    ]
