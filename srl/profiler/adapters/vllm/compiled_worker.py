"""Observe the real vLLM compiler backend in a dedicated profiling worker."""

import json
from pathlib import Path

from vllm.v1.worker.gpu_worker import Worker

from srl.cost.graph.semantic.compiler_fx import compiler_graph

from .compiler_api import compiler_backend, partitions, validate_capture


class CompilerCaptureWorker(Worker):
    def __init__(self, *args, **kwargs):
        from functools import wraps
        from unittest.mock import patch

        import torch

        from .native_dag import NativeCaptures

        backends = compiler_backend()
        self.compiler_graphs = []
        self.native_regions = NativeCaptures()
        self.native_hooks = self.native_regions.install(lambda: self.simrl_profile_active)
        self.simrl_profile_active = False
        self.simrl_initialized = False
        original = backends.VllmBackend.__call__
        bind = backends.compile_execution_fn

        def capture(backend, module, inputs):
            idx = len(self.compiler_graphs)
            graph = dict(prefix=backend.prefix, nodes=compiler_graph(module))
            self.compiler_graphs.append(graph)

            def marked(code, callables, names, consts=None):
                graph["stitch"], graph["pieces"] = partitions(backend, names)

                def wrapper(name, fn):
                    region = f"fx/{idx}/{name}"

                    @wraps(fn, updated=())
                    def run(*args, **kwargs):
                        if self.simrl_profile_active:
                            with torch.profiler.record_function("simrl/" + region):
                                return fn(*args, **kwargs)
                        if not self.simrl_initialized and torch.cuda.is_current_stream_capturing():
                            return self.native_regions.region(region, fn, args, kwargs)
                        return fn(*args, **kwargs)

                    return run

                bound = bind(code, {n: wrapper(n, fn) for n, fn in callables.items()}, names, consts)
                globals_ = getattr(getattr(bound, "func", None), "__globals__", None)
                if not isinstance(globals_, dict):
                    raise RuntimeError("Incompatible vLLM compile_execution_fn return value.")
                for i, name in enumerate(names):
                    symbol = f"__vllm_inlined_submods__{i}"
                    if symbol in globals_:
                        globals_[symbol] = wrapper(name, globals_[symbol])
                    elif not callable(callables.get(name)):
                        raise RuntimeError(f"No executable vLLM binding for {name!r}.")
                return bound

            with patch.object(backends, "compile_execution_fn", marked):
                return original(backend, module, inputs)

        self.compiler_hook = patch.object(backends.VllmBackend, "__call__", capture)
        self.compiler_hook.start()
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            self.compiler_hook.stop()
            self.native_hooks.close()
            raise

    def simrl_save_fx(self, folder):
        import torch
        from vllm.distributed import get_dp_group, get_ep_group, get_tp_group

        self.compiler_hook.stop()
        self.simrl_initialized = True
        rank = torch.distributed.get_rank()
        validate_capture(self.compiler_graphs, rank)
        path = Path(folder)
        (path / f"fx-rank{rank}.json").write_text(json.dumps(self.compiler_graphs))
        (path / f"native-rank{rank}.json").write_text(json.dumps(self.native_regions.manifest()))
        groups = {"tp": get_tp_group().ranks}
        if self.parallel_config.data_parallel_size > 1:
            groups["dp"] = get_dp_group().ranks
        if self.parallel_config.enable_expert_parallel:
            groups["ep"] = get_ep_group().ranks
        (path / f"groups-rank{rank}.json").write_text(json.dumps(groups))
        return any(
            n["target"].rsplit(".", 1)[-1].split("::")[-1] == "moe_forward"
            for graph in self.compiler_graphs
            for n in graph["nodes"]
        )

    def simrl_observe_groups(self):
        """Identify each observed collective by its process group and operation."""
        from functools import wraps

        import torch
        from vllm.distributed import get_dp_group, get_ep_group, get_tp_group

        if getattr(self, "simrl_groups_installed", False):
            return
        self.simrl_groups_installed = True
        groups = [get_tp_group(), get_dp_group()]
        if self.parallel_config.enable_expert_parallel:
            groups.append(get_ep_group())
        for group in {id(g): g for g in groups}.values():
            for method in (
                "all_gatherv",
                "reduce_scatterv",
                "all_to_all",
                "dispatch",
                "dispatch_router_logits",
                "combine",
            ):
                fn = getattr(group, method, None)
                if fn is None:
                    continue

                def wrap(fn, method, members):
                    @wraps(fn)
                    def invoke(*args, **kwargs):
                        label = f"simrl/group/{','.join(map(str, members))}/{method}"
                        if not self.simrl_profile_active:
                            if not self.simrl_initialized and torch.cuda.is_current_stream_capturing():
                                return self.native_regions.region(label, fn, args, kwargs, collective=True)
                            return fn(*args, **kwargs)
                        with torch.profiler.record_function(label):
                            return fn(*args, **kwargs)

                    return invoke

                setattr(group, method, wrap(fn, method, tuple(group.ranks)))

    def simrl_profile_start(self):
        import torch

        self.simrl_profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            experimental_config=torch._C._profiler._ExperimentalConfig(enable_cuda_sync_events=True),
        )
        self.simrl_profiler.start()
        self.simrl_profile_active = True

    def simrl_profile_end(self, folder):
        import torch

        rank = torch.distributed.get_rank()
        self.simrl_profile_active = False
        self.simrl_profiler.stop()
        self.simrl_profiler.export_chrome_trace(str(Path(folder) / f"rank{rank}.pt.trace.json.gz"))
        self.simrl_profiler = None
