from types import SimpleNamespace

import pytest

from srl.profiler.adapters.vllm import compiler_api


class Backend:
    split_gm: object
    piecewise_graphs: list

    def __call__(self, graph, inputs):
        return graph


def hooks():
    return SimpleNamespace(VllmBackend=Backend, compile_execution_fn=lambda code, callables, names, consts: None)


def test_installed_vllm_private_hooks():
    pytest.importorskip("vllm")
    compiler_api.compiler_backend()


@pytest.mark.parametrize("version", ["0.26.0", "0.26.0+cu130", "0.26.1.dev0+g568afb3a1.d20260818.precompiled"])
def test_release_and_pinned_development_build(version):
    compiler_api.check_version(version)
    compiler_api.check_hooks(hooks())


@pytest.mark.parametrize(
    "version", ["0.25.9", "0.26.0rc1", "0.26.0+g123456789", "0.26.1.dev0", "0.26.1.dev0+g568", "0.26.1", "unknown"]
)
def test_version_drift_is_explicit(version):
    with pytest.raises(RuntimeError, match="vLLM compiler version"):
        compiler_api.check_version(version)


@pytest.mark.parametrize("missing", ["__call__", "compile_execution_fn", "split_gm", "piecewise_graphs"])
def test_hook_drift_blocks_collection(monkeypatch, missing):
    module = hooks()
    if missing == "__call__":
        monkeypatch.delattr(Backend, missing)
    elif missing == "compile_execution_fn":
        module.compile_execution_fn = lambda code: None
    else:
        monkeypatch.delitem(Backend.__annotations__, missing)
    with pytest.raises(RuntimeError, match=missing):
        compiler_api.check_hooks(module)


def test_runtime_inventory_must_match_stitch_and_codegen(monkeypatch):
    backend = Backend()
    with pytest.raises(RuntimeError, match="split_gm"):
        compiler_api.partitions(backend, ["part"])
    monkeypatch.setattr(compiler_api, "compiler_graph", lambda module: module.graph)
    rows = [{"op": "call_function"}, {"op": "output"}]
    backend.split_gm = SimpleNamespace(graph=[{"op": "call_module", "target": "part"}, {"op": "output"}])
    backend.piecewise_graphs = [SimpleNamespace(submod_name="part", graph=SimpleNamespace(graph=rows))]
    stitch, pieces = compiler_api.partitions(backend, ["part"])
    compiler_api.validate_capture([dict(nodes=rows, stitch=stitch, pieces=pieces)], 3)
    with pytest.raises(RuntimeError, match="disagree"):
        compiler_api.partitions(backend, ["other"])
    backend.piecewise_graphs *= 2
    with pytest.raises(RuntimeError, match="Invalid"):
        compiler_api.partitions(backend, ["part"])


@pytest.mark.parametrize(
    "graphs", [[], [{}], [dict(nodes=[{"op": "output"}], stitch=[{"op": "output"}], pieces={"part": []})]]
)
def test_empty_capture_fails_before_serialization(graphs):
    with pytest.raises(RuntimeError, match="rank 3"):
        compiler_api.validate_capture(graphs, 3)


def test_forward_window_survives_deferred_sampling_and_restores_runner():
    from contextlib import ExitStack

    events = []

    def prepare():
        events.append("ready")

    def logits(x):
        events.append("logits")
        return x

    runner = SimpleNamespace(
        eplb=SimpleNamespace(prepare_forward=prepare), model=SimpleNamespace(compute_logits=logits)
    )
    active = None
    with ExitStack() as stack:
        compiler_api.observe_forward_logits(
            stack, runner, lambda: active, lambda b: events.append(("begin", b)), lambda b: events.append(("end", b))
        )
        runner.eplb.prepare_forward()
        active = 0
        runner.eplb.prepare_forward()
        active = None
        assert runner.model.compute_logits(5) == 5
        assert events == ["ready", "ready", ("begin", 0), "logits", ("end", 0)]
    assert runner.eplb.prepare_forward is prepare and runner.model.compute_logits is logits


def test_missing_logits_cannot_close_a_partial_capture():
    from contextlib import ExitStack

    runner = SimpleNamespace(
        eplb=SimpleNamespace(prepare_forward=lambda: None), model=SimpleNamespace(compute_logits=lambda: None)
    )
    with pytest.raises(RuntimeError, match="Missing logits"), ExitStack() as stack:
        compiler_api.observe_forward_logits(stack, runner, lambda: 7, lambda _: None, lambda _: None)
        runner.eplb.prepare_forward()


@pytest.mark.parametrize("graphs", [[], [{"pieces": {}}]])
def test_missing_partitions_are_rejected_on_disk(tmp_path, graphs):
    from srl.cost.graph.evidence import save
    from srl.cost.rollout.program.partitions import structures

    save(tmp_path / "fx-rank2.json", graphs)
    with pytest.raises(ValueError, match="rank 2"):
        structures(tmp_path, [2])
