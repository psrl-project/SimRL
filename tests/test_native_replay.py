from graphlib import CycleError

import pytest

from srl.cost.rollout.program.native_replay import bind_replay


def node(name, *parents):
    return dict(signature=["kernel", name, [1] * 3, [32, 1, 1]] if name else None, owner="fx/a", parents=parents)


def events(*names):
    return list(enumerate(dict(cat="kernel", name=n, args=dict(grid=[1] * 3, block=[32, 1, 1])) for n in names))


def test_cross_stream_fork_and_event_join_survive_replay_reordering():
    captured = dict(nodes=[node("root"), node(None, 0), node("a", 1), node("b", 1), node(None, 2, 3), node("join", 4)])
    owners, edges = bind_replay(captured, events("root", "b", "a", "join"), None)
    assert list(owners.values()) == ["fx/a"] * 4
    assert edges == {0: set(), 1: {0}, 2: {0}, 3: {1, 2}}
    with pytest.raises(ValueError, match="omitted"):
        bind_replay(captured, events("root", "a"), None)
    with pytest.raises(ValueError, match="matching"):
        bind_replay(captured, events("root", "join", "a", "b"), None)


def test_replay_rejects_cyclic_or_unidentifiable_capture():
    with pytest.raises(CycleError):
        bind_replay(dict(nodes=[node("a", 1), node("b", 0)]), events("a", "b"), None)
    with pytest.raises(ValueError, match="ready nodes"):
        bind_replay(dict(nodes=[node("a"), node("a"), node("b", 1)]), events("a", "a", "b"), None)


def test_indistinguishable_parallel_siblings_share_one_join():
    manifest = dict(nodes=[node("root"), node("same", 0), node("same", 0), node("join", 1, 2)])
    _, edges = bind_replay(manifest, events("root", "same", "same", "join"), None)
    assert edges == {0: set(), 1: {0}, 2: {0}, 3: {1, 2}}


@pytest.mark.parametrize("kernel", ["memcpy32_post", "memcpy128"])
def test_driver_copy_kernel_keeps_captured_copy_dependencies(kernel):
    captured = [node("write"), dict(signature=["gpu_memcpy"], owner="fx/copy", parents=[0]), node("use", 1)]
    owners, edges = bind_replay(dict(nodes=captured), events("write", kernel, "use"), None)
    assert owners[1] == "fx/copy"
    assert edges == {0: set(), 1: {0}, 2: {1}}
    captured[1]["owner"] = None
    owners, _ = bind_replay(dict(nodes=captured), events("write", kernel, "use"), None)
    assert owners[1] == "runner/graph_output_copy"
    with pytest.raises(ValueError, match="0 ready nodes"):
        bind_replay(dict(nodes=captured), events("write", "memcpy128_unrecognized", "use"), None)
    with pytest.raises(ValueError, match="0 ready nodes"):
        bind_replay(dict(nodes=captured), events(kernel, "write", "use"), None)
