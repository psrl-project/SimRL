"""Record native decoder region boundaries, expert assignments and compiler provenance."""

from __future__ import annotations

import inspect
import json
from contextlib import ExitStack
from functools import wraps

import torch
import torch.distributed as dist
from torch.utils._pytree import tree_leaves

from srl.cost.graph.semantic.compiler_fx import compiler_graph


def pipeline_device():
    import socket

    return dict(host=socket.gethostname(), gpu=str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid))


def _edge(value):
    return next((v for v in tree_leaves(value) if isinstance(v, torch.Tensor) and v.requires_grad), None)


def _event():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def _kind(module):
    return type(module).__module__ + "." + type(module).__qualname__


class CaptureHooks:
    """Own the observers installed for one independent calibration process."""

    def __init__(self, output, rank):
        self.output = output
        self.rank = rank
        self.cleanup = ExitStack()
        self.active = False
        self.exchanges = []

    def watch_pipeline(self):
        """Observe the blocking transaction, including both directions and any shape negotiation."""
        from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator

        communicate = P2PCommunicator._communicate

        def payload(tensor):
            if tensor is None:
                return None
            return dict(
                shape=list(tensor.shape), dtype=str(tensor.dtype), bytes=tensor.numel() * tensor.element_size()
            )

        @wraps(communicate)
        def observed(link, **kwargs):
            if not self.active:
                return communicate(link, **kwargs)
            if not kwargs.get("wait_on_reqs", True):
                raise ValueError("An asynchronous pipeline operation needs an explicit completion edge.")
            self.phase("pipeline")
            result = communicate(link, **kwargs)
            self.phase("sync")
            activation, gradient, handles = result
            if handles:
                raise ValueError("Unobserved pending pipeline communication.")
            sending = kwargs["tensor_send_next"] is not None
            if (sending or kwargs["recv_next"]) == (kwargs["recv_prev"] or kwargs["tensor_send_prev"] is not None):
                raise ValueError("Expected exactly one pipeline neighbor per blocking transaction.")
            downstream = sending or kwargs["recv_next"]
            config = link.config
            self.exchanges.append(
                dict(
                    peer=link.next_rank if downstream else link.prev_rank,
                    downstream=downstream,
                    forward=payload(kwargs["tensor_send_next"] if downstream else activation),
                    backward=payload(gradient if downstream else kwargs["tensor_send_prev"]),
                    implementation=dict(
                        backend=str(dist.get_backend(link.pp_group)),
                        batched=config.batch_p2p_comm,
                        sync=config.batch_p2p_sync,
                        variable=config.variable_seq_lengths,
                        ring=config.use_ring_exchange_p2p,
                    ),
                )
            )
            return result

        self._patch(P2PCommunicator, "_communicate", observed)

    def _patch(self, owner, name, value):
        own = name in vars(owner)
        old = vars(owner).get(name)
        setattr(owner, name, value)
        if own:
            self.cleanup.callback(setattr, owner, name, old)
        else:
            self.cleanup.callback(delattr, owner, name)

    def close(self):
        self.active = False
        self.cleanup.close()


class DecoderCapture(CaptureHooks):
    """Read the deployed mesh and observe either routing or compiler regions."""

    def __init__(self, context, output, rank, *, compile_regions=False):
        from megatron.core import parallel_state as ps

        if len(context.model) != 1 or ps.get_virtual_pipeline_model_parallel_world_size() is not None:
            raise ValueError("Decoder capture requires one noninterleaved chunk per stage.")
        super().__init__(output, rank)
        self.layout = []
        self.compiler = {}
        self.attached = set()
        self.phase_name = "sync"
        chunk = context.model[0]
        modules = list(chunk.named_modules())
        owners = [
            module
            for _, module in modules
            if callable(getattr(module, "compute_language_model_loss", None))
            and isinstance(getattr(module._modules.get("decoder"), "layers", None), torch.nn.ModuleList)
        ]
        if len(owners) != 1:
            raise ValueError("Expected one local language decoder stack.")
        self.decoder_owner = owners[0]
        stack = self.decoder_owner.decoder.layers
        self.mesh = {
            k: dist.get_process_group_ranks(group)
            for k, group in (
                ("tp", ps.get_tensor_model_parallel_group()),
                ("dp", ps.get_data_parallel_group()),
                ("ep", ps.get_expert_model_parallel_group()),
            )
        }
        self.mesh["replica"] = ps.get_data_parallel_rank()
        pp = ps.get_pipeline_model_parallel_world_size()
        if pp > 1:
            group = ps.get_pipeline_model_parallel_group()
            self.mesh.update(
                pp=dist.get_process_group_ranks(group),
                pipeline_device=pipeline_device(),
                stage=ps.get_pipeline_model_parallel_rank(),
                pre_process=bool(self.decoder_owner.pre_process),
                post_process=bool(self.decoder_owner.post_process),
                tied=bool(getattr(self.decoder_owner, "share_embeddings_and_output_weights", False)),
                sequence_parallel=bool(self.decoder_owner.config.sequence_parallel),
            )
        for i, layer in enumerate(stack):
            attn = layer.self_attention
            mlp = layer.mlp
            row = dict(index=i, attention=_kind(attn), mlp=_kind(mlp))
            if pp > 1:
                row["global_index"] = layer.layer_number - 1
            routed = hasattr(mlp, "router") and hasattr(mlp, "experts")
            if routed:
                row.update(
                    experts=list(mlp.local_expert_indices),
                    total_experts=mlp.config.num_moe_experts,
                    top_k=mlp.config.moe_router_topk,
                    dispatcher=_kind(mlp.token_dispatcher),
                )
            self.layout.append(row)
            if compile_regions:
                if routed:
                    self._compile(mlp.router, "gating")
                    self._compile(mlp.router, "routing")
                if hasattr(attn, "_apply_gated_norm"):
                    self._compile(attn, "_apply_gated_norm")
            elif routed:
                self.cleanup.callback(mlp.router.register_forward_hook(self._route_hook(i)).remove)

    def _compile(self, module, method):
        from functorch.compile import make_boxed_func
        from torch._dynamo.backends.common import aot_autograd

        key = _kind(module) + "." + method
        if key in self.attached:
            return
        self.attached.add(key)

        def capture(phase):
            def backend(gm, inputs):
                self.compiler.setdefault(key, {}).setdefault(phase, []).append(compiler_graph(gm))
                return make_boxed_func(gm.forward)

            return backend

        underlying = inspect.unwrap(getattr(type(module), method)).__get__(module, type(module))
        compiled = torch.compile(
            underlying,
            dynamic=True,
            backend=aot_autograd(fw_compiler=capture("forward"), bw_compiler=capture("backward")),
        )
        installed = set()
        owned = set()

        def instrument(cls):
            backward = cls.backward

            def backend(gm, example_inputs):
                self.compiler.setdefault(key, {}).setdefault("native_backward", []).append(compiler_graph(gm))
                return gm.forward

            derivative = torch.compile(backward, backend=backend, dynamic=True)

            @wraps(backward)
            def scoped(ctx, *args, **kwargs):
                if ctx not in owned:
                    return backward(ctx, *args, **kwargs)
                owned.remove(ctx)
                return derivative(ctx, *args, **kwargs)

            self._patch(cls, "backward", staticmethod(scoped))
            installed.add(cls)

        @wraps(underlying)
        def observed(*args, **kwargs):
            answer = compiled(*args, **kwargs)
            if method == "gating":
                queue = [t.grad_fn for t in tree_leaves(answer) if isinstance(t, torch.Tensor) and t.requires_grad]
                seen = set()
                while queue:
                    node = queue.pop(0)
                    if node is None or node in seen:
                        continue
                    seen.add(node)
                    cls = getattr(type(node), "_forward_cls", None)
                    if cls is not None and cls.__module__.startswith("megatron."):
                        owned.add(node)
                        if cls not in installed:
                            instrument(cls)
                        break
                    queue.extend(parent for parent, _ in node.next_functions)
            return answer

        self._patch(module, method, observed)

    def _route_hook(self, i):
        def hook(module, args, outputs):
            if self.active and self.phase_name == "forward":
                routing = outputs[1].detach()
                if routing.dtype != torch.bool or routing.ndim != 2:
                    raise ValueError("Expert capture requires the actual token by expert routing map.")
                self.routes[i] = routing

        return hook


class CompilerCapture(DecoderCapture):
    """Record AOTAutograd provenance separately from native timing."""

    def __init__(self, context, output, rank):
        super().__init__(context, output, rank, compile_regions=True)
        for module in context.model[0].modules():
            if hasattr(module, "self_attention") and hasattr(module, "mlp") and not hasattr(module.mlp, "router"):
                self._compile(module.mlp, "forward")

    def begin(self, index, layout):
        self.active = True

    def phase(self, name):
        self.phase_name = name

    def end(self):
        self.active = False
        payload = dict(rank=self.rank, mesh=self.mesh, layers=self.layout, compiler=self.compiler)
        path = self.output / f"capture-{self.rank}.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, default=str))
        temp.replace(path)
