"""Record native capture dependencies before the CUDA graph is instantiated."""

from collections import defaultdict
from contextlib import ExitStack
from ctypes import CDLL, byref, c_uint32, c_void_p
from functools import lru_cache
from unittest.mock import patch


def checked(fn, *args):
    rc, *result = fn(*args)
    if int(rc) != 0:
        raise RuntimeError(f"{fn.__name__}: {rc}")
    return result


def capture_info():
    import torch
    from cuda.bindings import driver as d

    stream = d.CUstream(torch.cuda.current_stream().cuda_stream)
    _, sequence, graph, *_ = checked(d.cuStreamGetCaptureInfo, stream)
    return str(sequence), graph


def graph_nodes(graph):
    from cuda.bindings import driver as d

    _, count = checked(d.cuGraphGetNodes, graph)
    return checked(d.cuGraphGetNodes, graph, count)[0] if count else []


@lru_cache(maxsize=32)
def trace_stream(handle, context):
    from ctypes.util import find_library

    import torch

    major = torch.version.cuda.split(".")[0]
    lib = CDLL(find_library("cupti") or f"libcupti.so.{major}")
    ident = c_uint32()
    rc = lib.cuptiGetStreamIdEx(c_void_p(context), c_void_p(handle), 0, byref(ident))
    if rc:
        raise RuntimeError(f"CUPTI stream lookup failed with code {rc}.")
    return ident.value


def snapshot(graph, owners, regions, collectives=None):
    from cuda.bindings import driver as d

    nodes = graph_nodes(graph)
    indices = {int(n): i for i, n in enumerate(nodes)}
    incoming = defaultdict(list)
    programmatic = defaultdict(list)
    *_, count = checked(d.cuGraphGetEdges_v2, graph)
    if count:
        sources, targets, annotations, _ = checked(d.cuGraphGetEdges_v2, graph, count)
        for source, target, info in zip(sources, targets, annotations, strict=True):
            parent, child = indices[int(source)], indices[int(target)]
            incoming[child].append(parent)
            if int(info.type):
                programmatic[child].append([parent, int(info.type), int(info.from_port), int(info.to_port)])
    result = []
    for node in nodes:
        (kind,) = checked(d.cuGraphNodeGetType, node)
        typ = d.CUgraphNodeType
        if kind == typ.CU_GRAPH_NODE_TYPE_KERNEL:
            (launch,) = checked(d.cuGraphKernelNodeGetParams, node)
            (symbol,) = checked(d.cuFuncGetName, launch.func)
            sig = [
                "kernel",
                symbol.decode(),
                [launch.gridDimX, launch.gridDimY, launch.gridDimZ],
                [launch.blockDimX, launch.blockDimY, launch.blockDimZ],
            ]
        elif kind == typ.CU_GRAPH_NODE_TYPE_MEMCPY:
            sig = ["gpu_memcpy"]
        elif kind == typ.CU_GRAPH_NODE_TYPE_MEMSET:
            sig = ["gpu_memset"]
        elif kind in (
            typ.CU_GRAPH_NODE_TYPE_EMPTY,
            typ.CU_GRAPH_NODE_TYPE_WAIT_EVENT,
            typ.CU_GRAPH_NODE_TYPE_EVENT_RECORD,
        ):
            sig = None
        else:
            raise ValueError(f"Unsupported device graph node type {kind}.")
        i = indices[int(node)]
        result.append(
            dict(signature=sig, parents=sorted(incoming[i]), programmatic=programmatic[i], owner=owners.get(int(node)))
        )
        if collectives and int(node) in collectives:
            result[-1]["collective"] = collectives[int(node)]
    return dict(nodes=result, regions=regions)


class NativeCaptures:
    def __init__(self):
        self.graphs = {}
        self.owners = defaultdict(dict)
        self.collectives = defaultdict(dict)
        self.regions = defaultdict(list)

    def region(self, name, fn, args, kwargs, *, collective=False):
        sequence, graph = capture_info()
        before = {int(n) for n in graph_nodes(graph)}
        result = fn(*args, **kwargs)
        if not collective:
            self.regions[sequence].append(name)
        owners = self.collectives if collective else self.owners
        for node in graph_nodes(graph):
            if int(node) not in before:
                owners[sequence].setdefault(int(node), name)
        return result

    def install(self, active):
        import torch
        from cuda.bindings import driver as d

        cls = torch.cuda.CUDAGraph
        end, replay = cls.capture_end, cls.replay

        def capture_end(graph, *args, **kwargs):
            sequence, handle = capture_info()
            self.graphs[sequence] = snapshot(
                handle,
                self.owners.pop(sequence, {}),
                self.regions.pop(sequence, []),
                self.collectives.pop(sequence, {}),
            )
            graph._simrl_capture = sequence
            return end(graph, *args, **kwargs)

        def graph_replay(graph, *args, **kwargs):
            if active() and hasattr(graph, "_simrl_capture"):
                (context,) = checked(d.cuCtxGetCurrent)
                stream = trace_stream(torch.cuda.current_stream().cuda_stream, int(context))
                with torch.profiler.record_function(f"simrl/native/{graph._simrl_capture}/{stream}"):
                    return replay(graph, *args, **kwargs)
            return replay(graph, *args, **kwargs)

        stack = ExitStack()
        stack.enter_context(patch.object(cls, "capture_end", capture_end))
        stack.enter_context(patch.object(cls, "replay", graph_replay))
        return stack

    def manifest(self):
        return dict(format="native.dag.v1", graphs=self.graphs)
