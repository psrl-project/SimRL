"""Verify unit transfer caching and per-rank clocks."""

import pytest


def test_port_cache_tracks_numeric_trials_without_reusing_absolute_clocks():
    import numpy as np

    from srl.cost.graph import ExecutionGraph, KernelNode, Phase, Stream
    from srl.cost.training.megatron.program.ports import ScheduleUnitPorts, TransferCache

    graph = ExecutionGraph(
        (
            KernelNode("x", Stream.COMPUTE, Phase.FORWARD, duration_s=1),
            KernelNode("y", Stream.COMM, Phase.FORWARD, duration_s=1),
            KernelNode("end", Stream.COMPUTE, Phase.FORWARD, depends_on=("x", "y"), duration_s=1),
        )
    )
    ports = ScheduleUnitPorts(graph, ("end",))
    costs = np.array([[1.0, 5.0, 2.0], [5.0, 1.0, 1.0]])
    other = costs[::-1].copy()
    cache = TransferCache(capacity=2)
    a, b, c = cache.resolve((ports,) * 3, (costs, costs.copy(), other))
    assert a is b and cache.info()["batches"] == 1
    np.testing.assert_array_equal(a, ports.transfer(costs))
    np.testing.assert_array_equal(c, ports.transfer(other))
    assert cache.hits == 1 and cache.misses == 2
    # The same local prices produce two different critical predecessors.
    assert np.max(a[0, :, 0] + [10, 0]) == 13
    assert np.max(a[0, :, 0] + [0, 10]) == 17
    costs[0, 0] = 11
    (new,) = cache.resolve((ports,), (costs,))
    assert new[0, 0, 0] == 13 and not new.flags.writeable
    assert cache.misses == 3 and cache.info()["entries"] == 2
    small = TransferCache(max_bytes=1)
    small.resolve((ports,), (costs,))
    assert small.info()["bytes"] == 0
    with pytest.raises(ValueError, match="Invalid unit"):
        cache.resolve((ports,), (costs * np.nan,))


def test_joint_wire_and_rank_clocks_do_not_mask_missing_panels():
    import numpy as np

    from srl.cost.graph import ExecutionGraph, KernelNode, Phase, Stream
    from srl.cost.training.megatron.program.ports import ScheduleUnitPorts, TransferCache

    ports = ScheduleUnitPorts(ExecutionGraph((KernelNode("x", Stream.COMPUTE, Phase.SYNC, duration_s=0),)), ("x",))
    with pytest.raises(ValueError):
        TransferCache().resolve((ports,), [np.zeros((2, 2))])
    with pytest.raises(ValueError):
        TransferCache().resolve((ports,), [])
