"""Record disjoint launch intervals and their native module and collective ownership."""

from __future__ import annotations

import gzip
import inspect
import json
from collections import Counter
from functools import wraps
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils._pytree import tree_leaves

from .capture_hooks import DecoderCapture, _edge, _event


def _tensor(value):
    """Record the primary tensor interface, without materializing tensor contents or synchronizing."""
    tensor = next((x for x in tree_leaves(value) if isinstance(x, torch.Tensor)), None)
    if tensor is None:
        return None
    return [str(tensor.dtype), list(tensor.shape)]


class ProgramCapture(DecoderCapture):
    """Own every interval between consecutive timestamps exactly once on the issuing stream."""

    def __init__(self, context, output: Path, rank: int, deployment: dict):
        super().__init__(context, output, rank)
        from megatron.core.pipeline_parallel import schedules
        from megatron.core.utils import get_model_config

        self.warmup = deployment["warmup"]
        self.opt = None
        self.in_call = False
        self.pending = {}
        self._bind_wait()
        self.owned = set()
        chunk = context.model[0]
        root = self.decoder_owner
        if deployment.get("pp", 1) > 1:
            self.watch_pipeline()
        for i, layer in enumerate(root.decoder.layers):
            self._module(layer.self_attention, i, "attention")
            self._module(layer.mlp, i, "mlp")
            if hasattr(layer.mlp, "experts"):
                self._module(layer.mlp.experts, i, "experts")
            if deployment.get("recompute") == "selective" and hasattr(layer.self_attention, "core_attention"):
                self._module(layer.self_attention.core_attention, i, "core_attn")
        for name, module in root.named_modules():
            if name.endswith("embedding") and hasattr(module, "word_embeddings"):
                self._module(module, -1, "embedding")
            if name.endswith("decoder.final_layernorm"):
                self._module(module, -1, "final_norm")
        if self.mesh.get("post_process", True):
            self._module(root.output_layer, -1, "projection")
            self._method(root, "compute_language_model_loss", "loss")
        self._method(schedules, "forward_step_calc_loss", "reduce_loss")
        self._method(chunk, "zero_grad_buffer", "zero_buffer")
        self._method(context.optimizer, "zero_grad", "zero_optimizer")
        self._method(get_model_config(chunk), "finalize_model_grads_func", "finalize_gradients")
        for name in (
            "all_to_all_single",
            "all_reduce",
            "all_gather_into_tensor",
            "all_gather",
            "broadcast",
            "reduce_scatter_tensor",
            "reduce_scatter",
            "barrier",
            "reduce",
            "_all_gather_base",
            "_reduce_scatter_base",
            "gather",
            "scatter",
            "all_to_all",
        ):
            if hasattr(dist, name):
                self._collective(name)
        if deployment.get("optimizer_cpu_offload"):
            from .optimizer_probe import HybridOptimizerProbe

            self.opt = HybridOptimizerProbe(context.optimizer)
            for index, hybrid in enumerate(self.opt.hybrids):
                self._method(hybrid, "step", f"offload/{index}")
            for handle in self.opt.handles:
                self.cleanup.callback(handle.remove)
        config = json.loads((Path(deployment["checkpoint"]) / "config.json").read_text())
        record = dict(
            rank=rank,
            mesh=self.mesh,
            layers=self.layout,
            deployment=deployment,
            model=config.get("text_config", config),
            placement=self.opt.domain if self.opt else [],
            device=torch.cuda.get_device_name(),
            torch_version=torch.__version__,
            cuda=torch.version.cuda,
        )
        (self.output / f"inventory-{rank}.json").write_text(json.dumps(record, default=str))

    def _module(self, module, layer, name):
        if module in self.owned:
            raise ValueError("Shared native modules require explicit call site ownership.")
        self.owned.add(module)

        def enter(owner, args, kwargs):
            if self.active:
                self._enter(layer, name)
                self._interface("input", (args, kwargs))

        def leave(owner, args, output):
            if self.active:
                self._interface("output", output)
                self._leave()
                edge = _edge(output)
                if edge is not None:
                    edge.register_hook(lambda grad: self._gradient(layer, name, grad))

        self.cleanup.callback(module.register_forward_pre_hook(enter, with_kwargs=True).remove)
        self.cleanup.callback(module.register_forward_hook(leave).remove)

    def _method(self, obj, name, tag):
        original = getattr(obj, name)

        @wraps(original)
        def record(*args, **kwargs):
            if not self.active:
                return original(*args, **kwargs)
            self._enter(-1, tag)
            value = original(*args, **kwargs)
            self._leave()
            if tag == "loss":
                edge = _edge(value)
                if edge is not None:
                    edge.register_hook(lambda grad: self._gradient(-1, tag, grad))
            return value

        self._patch(obj, name, record)

    def _collective(self, name):
        original = getattr(dist, name)
        params = inspect.signature(original)

        @wraps(original)
        def record(*args, **kwargs):
            if not self.active or self.in_call:
                return original(*args, **kwargs)
            call = params.bind(*args, **kwargs).arguments
            group = call.get("group")
            members = dist.get_process_group_ranks(group) if group is not None else list(range(dist.get_world_size()))
            if len(members) <= 1:
                return original(*args, **kwargs)
            tensor = next(
                (
                    call[k]
                    for k in ("input", "input_tensor", "tensor", "output")
                    if isinstance(call.get(k), torch.Tensor)
                ),
                None,
            )
            tag = dict(
                op=name,
                members=members,
                asynchronous=bool(call.get("async_op", False)),
                dtype=str(tensor.dtype) if tensor is not None else "",
                src=call.get("src"),
                shape=list(tensor.shape) if tensor is not None else [],
                reduce_op=str(call.get("op", "")),
            )
            if name == "all_to_all_single":
                for field, sizes, data in (
                    ("send", "input_split_sizes", "input"),
                    ("recv", "output_split_sizes", "output"),
                ):
                    values = call.get(sizes)
                    tag[field] = (
                        list(map(int, values))
                        if values is not None
                        else [call[data].shape[0] // len(members)] * len(members)
                    )
            previous = self.current
            self._mark(dict(previous, collective=tag))
            self.in_call = True
            try:
                result = original(*args, **kwargs)
                if tag["asynchronous"] and isinstance(result, dist.Work):
                    self.pending[result] = (len(self.windows), len(self.marks) - 1)
                return result
            finally:
                self.in_call = False
                self._mark(previous)

        self._patch(dist, name, record)

    def _bind_wait(self):
        original = dist.Work.wait

        @wraps(original)
        def wait(work, *args, **kwargs):
            origin = self.pending.pop(work, None) if self.active and not self.in_call else None
            if origin is None:
                return original(work, *args, **kwargs)
            previous = self.current
            self._mark(dict(previous, wait=[len(self.windows) - origin[0], origin[1]]))
            try:
                return original(work, *args, **kwargs)
            finally:
                self._mark(previous)

        self._patch(dist.Work, "wait", wait)

    def _interface(self, direction, value):
        key = f"{len(self.windows)}/{len(self.marks) - 1}/{direction}"
        if key in self.interfaces:
            raise ValueError("Duplicate native tensor interface.")
        self.interfaces[key] = _tensor(value)

    def _gradient(self, layer, name, grad):
        if self.active:
            self._mark(dict(layer=layer, op=name + "_grad"))
            self._interface("gradient", grad)

    def _enter(self, layer, name):
        self.stack.append(self.current)
        self._mark(dict(layer=layer, op=name, replay=self.phase_name == "backward"))

    def _leave(self):
        self._mark(self.stack.pop())

    def _mark(self, current):
        self.current = current
        self.marks.append((_event(), current))

    def begin(self, index, layout):
        self.active = index >= self.warmup
        if not self.active:
            return
        self.exchanges = []
        self.index = index - self.warmup
        self.plan = layout
        self.routes = {}
        self.route_rows = []
        self.windows = []
        self.interfaces = {}
        self.stack = []
        self.counts = Counter()
        self.phase_name = None
        self.phase("sync")

    def phase(self, name):
        if not self.active:
            return
        if self.stack:
            raise ValueError("An open native module crosses a training phase boundary.")
        cut = _event()
        if self.phase_name is not None:
            self.windows.append((self.phase_name, self.micro, self.marks, cut))
            if self.phase_name == "forward":
                self.route_rows.append(self.routes)
        if name == "forward":
            self.routes = {}
        self.phase_name = name
        self.micro = self.counts[name] if name in ("forward", "backward") else -1
        self.counts[name] += 1
        self.current = dict(layer=-1, op="optimizer_update" if name == "optimizer" else name + "_envelope")
        self.marks = [(cut, self.current)]

    def end(self):
        if not self.active:
            if self.opt:
                self.opt.sample()
            return
        self.phase("end")
        if self.pending:
            raise ValueError("Missing explicit wait on an asynchronous training operation.")
        self.active = False
        torch.cuda.synchronize()
        rows = []
        for phase, micro, marks, stop in self.windows:
            events = [a for a, _ in marks[1:]] + [stop]
            chunks = [dict(detail, us=a.elapsed_time(b) * 1000) for (a, detail), b in zip(marks, events, strict=True)]
            rows.append(dict(phase=phase, micro=micro, chunks=chunks))
        routes = [{str(i): mask.sum(0).tolist() for i, mask in row.items()} for row in self.route_rows]
        result = dict(
            layout=self.plan,
            windows=rows,
            routes=routes,
            interfaces=self.interfaces,
            offload=self.opt.sample() if self.opt else {},
        )
        if self.exchanges:
            result["pipeline"] = self.exchanges
        file = self.output / f"rank-{self.rank}-step-{self.index}.json.gz"
        with gzip.open(file, "wt", compresslevel=2) as stream:
            json.dump(result, stream, separators=(",", ":"), allow_nan=False)
