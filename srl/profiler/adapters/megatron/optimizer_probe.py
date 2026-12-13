"""Measure the native hybrid optimizer at its gradient, update and copy boundaries."""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch


def optimizer_host() -> dict:
    """Describe the actual Linux CPU and GPU placement before timing any optimizer step."""
    affinity = sorted(os.sched_getaffinity(0))
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    bus = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    device = Path("/sys/bus/pci/devices") / bus / "numa_node"
    nodes = {}
    for node in sorted(Path("/sys/devices/system/node").glob("node[0-9]*")):
        cpus = {int(p.name[3:]) for p in node.glob("cpu[0-9]*")}
        local = sorted(cpus.intersection(affinity))
        if local:
            nodes[node.name] = local
    if not device.exists() or set(affinity) != {cpu for group in nodes.values() for cpu in group}:
        raise ValueError("The offload probe requires visible GPU and CPU NUMA topology.")
    status = Path("/proc/self/status").read_text().splitlines()
    cpu = Path("/proc/cpuinfo").read_text().splitlines()
    policies = {line.split()[1] for line in Path("/proc/self/numa_maps").read_text().splitlines() if " heap " in line}
    return dict(
        affinity=affinity,
        threads=torch.get_num_threads(),
        cpu_model=next(line.split(":", 1)[1].strip() for line in cpu if line.startswith("model name")),
        cpu_nodes=nodes,
        memory_nodes=next(line.split()[-1] for line in status if line.startswith("Mems_allowed_list:")),
        memory_policy=sorted(policies),
        gpu_numa=int(device.read_text()),
        gpu_uuid=str(props.uuid),
        local_world_size=int(os.environ.get("LOCAL_WORLD_SIZE", "1")),
    )


def _params(opt):
    return [p for group in opt.param_groups for p in group["params"]]


def _stamp(stream):
    event = torch.cuda.Event(enable_timing=True)
    event.record(stream)
    return event


def _native_hybrids(optimizer):
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer

    children = getattr(optimizer, "chained_optimizers", [optimizer])
    hybrids = [getattr(c, "optimizer", c) for c in children]
    if not hybrids or any(not isinstance(h, HybridDeviceOptimizer) for h in hybrids):
        raise ValueError("This optimizer chain requires an explicit placement for every child.")
    return hybrids


def _placement(hybrid, host):
    cpu, gpu = hybrid.cpu_optimizers, hybrid.gpu_optimizer
    buckets = []
    for opt in cpu:
        shard = []
        for p in _params(opt):
            original = hybrid.cpu_copys_map_gpu_param[p]
            shard.append((p.numel(), str(original.dtype), str(p.dtype)))
        buckets.append(shard)
    return dict(
        buckets=buckets,
        cpu_optimizer=type(cpu[0]).__qualname__ if cpu else None,
        gpu_optimizer=type(gpu).__qualname__ if gpu else None,
        gpu_params=[(p.numel(), str(p.dtype)) for p in _params(gpu)] if gpu else [],
        overlap=hybrid.overlap_cpu_optimizer_d2h_h2d,
        threads=host["threads"],
        host=host,
        pin_grad=hybrid.pin_cpu_grads,
        pin_params=hybrid.pin_cpu_params,
    )


def optimizer_placement(optimizer):
    """Read the physical sub-optimizer inventory at setup, before any training step."""
    host = optimizer_host()
    return [_placement(h, host) for h in _native_hybrids(optimizer)]


class HybridOptimizerProbe:
    """Attach once to the actual optimizer on one rank of an independent calibration."""

    def __init__(self, optimizer):
        self.hybrids = _native_hybrids(optimizer)
        self.pending = {}
        self.done = {}
        self.host = {}
        self.domain = optimizer_placement(optimizer)
        self.handles = []
        for index, hybrid in enumerate(self.hybrids):
            self._instrument(index, hybrid)

    def _instrument(self, index, hybrid):
        cpu = hybrid.cpu_optimizers
        gpu = hybrid.gpu_optimizer
        d2h = hybrid._d2h_stream
        h2d = hybrid._h2d_stream
        probe = self
        groups = {opt: i for i, opt in enumerate(cpu)}

        class ReadyEvents(dict):
            def __setitem__(self, opt, event):
                i = groups[opt]
                key = f"{index}/d2h/{i}"
                end = _stamp(d2h)
                start = probe.pending[index] if i == 0 else probe.done[f"{index}/d2h/{i-1}"][1]
                probe.done[key] = (start, end)
                super().__setitem__(opt, event)

        if hybrid._cpu_optimizer_map_data_event:
            raise ValueError("Cannot attach during a live optimizer update.")
        hybrid._cpu_optimizer_map_data_event = ReadyEvents()
        original = hybrid._set_sub_optimizer_grads

        def stage_grads():
            self.pending[index] = _stamp(d2h)
            return original()

        hybrid._set_sub_optimizer_grads = stage_grads
        if gpu:
            key = f"{index}/gpu/0"
            def start_gpu(*args):
                self.pending[key] = _stamp(torch.cuda.current_stream())
            def end_gpu(*args):
                self.done[key] = (self.pending[key], _stamp(torch.cuda.current_stream()))
            self.handles.extend([gpu.register_step_pre_hook(start_gpu), gpu.register_step_post_hook(end_gpu)])
        for i, opt in enumerate(cpu):
            cpu_key, copy_key = f"{index}/cpu/{i}", f"{index}/h2d/{i}"
            def start_cpu(*args, k=cpu_key):
                self.pending[k] = time.perf_counter()
            def end_cpu(*args, k=cpu_key, c=copy_key):
                self.host[k] = time.perf_counter() - self.pending[k]
                if hybrid.overlap_cpu_optimizer_d2h_h2d:
                    # The native copy will wait on this event. Charge only work
                    # after the wait; its producer is already a graph dependency.
                    h2d.wait_stream(torch.cuda.current_stream())
                self.pending[c] = _stamp(h2d)
            def end_copy(*args, c=copy_key):
                self.done[c] = (self.pending[c], _stamp(h2d))
            self.handles.append(opt.register_step_pre_hook(start_cpu))
            # The native post hook enqueues the copy. Bracket it without changing its order.
            before = opt.register_step_post_hook(end_cpu)
            opt._optimizer_step_post_hooks.move_to_end(before.id, last=False)
            self.handles.extend([before, opt.register_step_post_hook(end_copy)])

    def sample(self):
        """Read a completed step after the caller has synchronized the device."""
        result = {k: a.elapsed_time(b) / 1000 for k, (a, b) in self.done.items()}
        result.update(self.host)
        self.done.clear()
        self.host.clear()
        return result
