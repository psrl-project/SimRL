"""Shared test fixtures."""

import sys
import types
from enum import Enum


def _stub_psrl_staleness():
    """Create a stub for psrl.workers.ps.staleness module and its api.

    This is a workaround for the installed psrl package missing the staleness module.
    See MEMORY.md: "⚠️ 装的 psrl 缺 staleness 模块，整个 srl.policy 包跑不起来"
    """
    # Create parent modules
    psrl = types.ModuleType("psrl")
    psrl_workers = types.ModuleType("psrl.workers")
    psrl_ps = types.ModuleType("psrl.workers.ps")
    psrl_staleness = types.ModuleType("psrl.workers.ps.staleness")
    psrl_staleness_api = types.ModuleType("psrl.workers.ps.staleness.api")

    # Register the hierarchy
    sys.modules["psrl"] = psrl
    sys.modules["psrl.workers"] = psrl_workers
    sys.modules["psrl.workers.ps"] = psrl_ps
    sys.modules["psrl.workers.ps.staleness"] = psrl_staleness
    sys.modules["psrl.workers.ps.staleness.api"] = psrl_staleness_api

    # Create stub classes/enums that might be imported
    class BufferStatus(Enum):
        EMPTY = 0
        OCCUPIED = 1
        RESERVED = 2

    class EntryCategory(Enum):
        PREFILL = 0
        DECODE = 1

    class EntryInfo:
        pass

    class InventorySnapshot:
        pass

    class BufferView:
        pass

    class StalenessInventory:
        pass

    class _Replay:
        pass

    def forecast_ready_times(*args, **kwargs):
        """Stub for forecast_ready_times function."""
        return []

    psrl_staleness.BufferStatus = BufferStatus
    psrl_staleness.EntryCategory = EntryCategory
    psrl_staleness.EntryInfo = EntryInfo
    psrl_staleness.InventorySnapshot = InventorySnapshot
    psrl_staleness.BufferView = BufferView
    psrl_staleness.StalenessInventory = StalenessInventory
    psrl_staleness.forecast_ready_times = forecast_ready_times

    psrl_staleness_api._Replay = _Replay

    # Also add them to the module so they're importable
    psrl_staleness.__all__ = [
        "BufferStatus",
        "EntryCategory",
        "EntryInfo",
        "InventorySnapshot",
        "BufferView",
        "StalenessInventory",
        "forecast_ready_times",
    ]


_stub_psrl_staleness()
