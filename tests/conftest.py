"""Shared test fixtures."""

import sys
import types
from unittest.mock import MagicMock

# Stub the missing psrl.workers.ps.staleness module to allow imports to proceed.
# The module is part of a shared psrl installation that's missing this component.
psrl_workers = types.ModuleType("psrl.workers")
psrl_workers_ps = types.ModuleType("psrl.workers.ps")
psrl_workers_ps_staleness = types.ModuleType("psrl.workers.ps.staleness")

# Create placeholder classes for the imports that fail
class BufferStatus:
    def __init__(self, *args, **kwargs):
        pass

class EntryCategory:
    def __init__(self, *args, **kwargs):
        pass

class EntryInfo:
    def __init__(self, *args, **kwargs):
        pass

class BufferView:
    def __init__(self):
        self.buffer_id = 0
        self.ready_num_entries = 0
        self.n_occupied = 0
        self.reserved = []

class InventorySnapshot:
    def __init__(self, *args, **kwargs):
        self.buffers = [BufferView()]

# StalenessInventory needs to accept constructor arguments and respond to method calls
class StalenessInventory:
    def __init__(self, **kwargs):
        self.data_tracker = {}
        self.buffers = {}
        self.rollout_n = 1

    def ensure_buffer_exists(self, *args, **kwargs):
        pass

    def get_empty_entries_total_num(self, *args, **kwargs):
        # Return a large number to allow admissions
        return 1000

    def reserve_data(self, *args, **kwargs):
        # Return a tuple of (buffer_id, entry_id)
        return (0, 0)

    def get_snapshot(self, *args, **kwargs):
        # Return a snapshot with empty buffers
        return InventorySnapshot()

    def snapshot(self, *args, **kwargs):
        # Return a snapshot with empty buffers
        return InventorySnapshot()

    def __getattr__(self, name):
        # For any other method, return a MagicMock that returns reasonable values
        mock = MagicMock()
        # If the method name suggests it returns a snapshot, return one
        if 'snapshot' in name.lower():
            mock.return_value = InventorySnapshot()
        else:
            mock.return_value = None
        return mock

def forecast_ready_times(*args, **kwargs):
    return InventorySnapshot()

psrl_workers_ps_staleness.BufferStatus = BufferStatus
psrl_workers_ps_staleness.EntryCategory = EntryCategory
psrl_workers_ps_staleness.EntryInfo = EntryInfo
psrl_workers_ps_staleness.InventorySnapshot = InventorySnapshot
psrl_workers_ps_staleness.StalenessInventory = StalenessInventory
psrl_workers_ps_staleness.forecast_ready_times = forecast_ready_times

sys.modules["psrl.workers"] = psrl_workers
sys.modules["psrl.workers.ps"] = psrl_workers_ps
sys.modules["psrl.workers.ps.staleness"] = psrl_workers_ps_staleness
