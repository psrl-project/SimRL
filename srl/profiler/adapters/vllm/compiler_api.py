"""Validate private vLLM compiler hooks before recording any deployment evidence."""

from __future__ import annotations

import inspect

from packaging.version import InvalidVersion, Version

from srl.cost.graph.semantic.compiler_fx import compiler_graph

from .config import PINNED_VLLM_COMMIT, PINNED_VLLM_VERSION


def check_version(version: str) -> None:
    """The pinned source checkout reports the next patch's development version."""
    try:
        build = Version(version)
    except InvalidVersion as exc:
        raise RuntimeError(f"Unrecognized vLLM compiler version {version!r}.") from exc
    release = Version(PINNED_VLLM_VERSION)
    dev = f"{release.major}.{release.minor}.{release.micro + 1}.dev0"
    revision = (build.local or "").split(".")[0]
    pinned = revision.startswith("g") and len(revision) >= 9 and PINNED_VLLM_COMMIT.startswith(revision[1:])
    if build.public == release.public and (not revision.startswith("g") or pinned):
        return
    if build.public == dev and pinned:
        return
    raise RuntimeError(
        f"Unsupported vLLM compiler version {version!r}. Capture requires vLLM {release} "
        f"or its pinned source build {PINNED_VLLM_COMMIT}. Revalidate the private hooks before upgrading."
    )


def check_hooks(backends) -> None:
    backend = getattr(backends, "VllmBackend", None)
    if not inspect.isclass(backend):
        raise RuntimeError("Missing vLLM compiler class VllmBackend.")
    # A class has a callable metaclass even when its instances have no __call__.
    for name, fn, count in (
        ("VllmBackend.__call__", vars(backend).get("__call__"), 3),
        ("compile_execution_fn", getattr(backends, "compile_execution_fn", None), 4),
    ):
        try:
            inspect.signature(fn).bind(*([None] * count))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"Incompatible vLLM compiler hook {name}.") from exc
    for attr in ("split_gm", "piecewise_graphs"):
        if attr not in inspect.get_annotations(backend):
            raise RuntimeError(f"Missing vLLM compiler field VllmBackend.{attr}.")


def compiler_backend():
    import vllm

    check_version(vllm.__version__)
    import vllm.compilation.backends as backends

    check_hooks(backends)
    return backends


def partitions(backend, names):
    """Check the instance fields populated by split_graph before wrapping codegen."""
    split = getattr(backend, "split_gm", None)
    items = getattr(backend, "piecewise_graphs", None)
    if not hasattr(split, "graph") or not items:
        raise RuntimeError("vLLM did not populate split_gm and piecewise_graphs.")
    stitch = compiler_graph(split)
    pieces = {}
    for item in items:
        name = getattr(item, "submod_name", None)
        if not name or name in pieces or not hasattr(getattr(item, "graph", None), "graph"):
            raise RuntimeError(f"Invalid vLLM FX partition {name!r}.")
        pieces[name] = compiler_graph(item.graph)
    calls = [node["target"] for node in stitch if node["op"] == "call_module"]
    if sorted(calls) != sorted(pieces) or sorted(calls) != sorted(names):
        raise RuntimeError("vLLM FX partitions, call sites and execution bindings disagree.")
    return stitch, pieces


def validate_capture(graphs, rank):
    """Refuse partial or empty output even when vLLM skipped the compiler callback."""
    if not graphs:
        raise RuntimeError(f"No compiled FX partitions on rank {rank}.")
    for index, graph in enumerate(graphs):
        pieces = graph.get("pieces")
        if not pieces or not graph.get("stitch") or not graph.get("nodes"):
            raise RuntimeError(f"Incomplete compiled FX graph {index} on rank {rank}.")
        for rows in (graph["nodes"], graph["stitch"], *pieces.values()):
            if len(rows) < 2 or rows[-1]["op"] != "output":
                raise RuntimeError(f"Empty or truncated FX partition in graph {index} on rank {rank}.")


def observe_forward_logits(stack, runner, active_batch, begin, finish):
    """Time the V2 runner from the end of EPLB preparation through logits submission.

    Sampling may happen after execute_model has returned. The runner holds one
    execute_model_state until sample_tokens consumes it. Mirror that lifetime.
    """
    from unittest.mock import patch

    prepare = getattr(getattr(runner, "eplb", None), "prepare_forward", None)
    logits = getattr(getattr(runner, "model", None), "compute_logits", None)
    if not callable(prepare) or not callable(logits):
        raise RuntimeError("The vLLM V2 runner requires eplb.prepare_forward and model.compute_logits.")
    pending = None

    def prepare_forward(*args, **kwargs):
        nonlocal pending
        result = prepare(*args, **kwargs)
        bid = active_batch()
        if bid is not None:
            if pending is not None:
                raise RuntimeError(f"Missing logits for vLLM batch {pending}.")
            pending = bid
            begin(bid)
        return result

    def compute_logits(*args, **kwargs):
        nonlocal pending
        result = logits(*args, **kwargs)
        if pending is not None:
            finish(pending)
            pending = None
        return result

    def validate():
        if pending is not None:
            raise RuntimeError(f"Missing logits for vLLM batch {pending}.")

    stack.callback(validate)
    stack.enter_context(patch.object(runner.eplb, "prepare_forward", prepare_forward))
    stack.enter_context(patch.object(runner.model, "compute_logits", compute_logits))
