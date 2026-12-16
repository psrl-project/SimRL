"""Non-interleaved schedules, measured wire shapes and joint cross-stage pricing."""

import gzip
import json
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest
from training_pipeline_fixtures import _capture, _inventory, _program, _rows, _sample, _write

from srl.cost.graph import ExecutionGraph, KernelNode, Phase, Stream
from srl.cost.training.base import TrainingParallelism, TrainingWorkload
from srl.cost.training.megatron.program.adapter import MissingTrainingPrices, ProgramLatency
from srl.cost.training.megatron.program.blocks import schedule, validate_inventory
from srl.cost.training.megatron.program.fit import compile_program
from srl.cost.training.megatron.program.library import TrainingLibrary
from srl.cost.training.megatron.program.lower import ScheduleUnit, lower_unit
from srl.cost.training.megatron.program.pipeline import Exchange, Pipeline
from srl.cost.training.megatron.program.pipeline.pricing import PipelinePrices, exchange_position
from srl.cost.training.megatron.program.pricing import PriceSurface, price_position
from srl.cost.training.megatron.program.runtime import TrainingProgram
from srl.cost.training.megatron.program.schedule import ScheduleEvaluator
from srl.cost.training.megatron.program.supplement import add_boundaries
from srl.cost.training.megatron.program.timeline import Timeline
from srl.cost.training.megatron.program.width import interpolate_width
from srl.profiler.adapters.megatron.mixed_runtime import _intermediate_batch


@pytest.mark.parametrize("packed", [False, True])
def test_middle_stage_keeps_token_and_position_geometry_without_loss(packed):
    batch = dict(tokens=object(), position_ids=object(), labels=object(), loss_mask=object())
    if packed:
        batch.update(cu_seqlens=[0, 8, 12], max_seqlen=8)
    tokens, labels, mask, attention, positions, cu, _, maximum, _, _ = _intermediate_batch(batch)
    assert tokens is batch["tokens"] and positions is batch["position_ids"]
    assert labels is mask is attention is None
    assert cu is batch.get("cu_seqlens") and maximum == batch.get("max_seqlen")


@pytest.mark.parametrize(("pp", "count"), [(2, 1), (2, 4), (3, 2), (3, 7), (4, 4), (8, 3), (8, 16)])
def test_balanced_pipeline_time_and_bubble(pp, count):
    ranks = _inventory(pp, count)
    plan = Pipeline(ranks, count)
    blocks = schedule(count)
    units = {}
    for block in blocks:
        lines = [[dict(op=block.phase, layer=-1)] for _ in ranks]
        units[block.unit] = lower_unit(block.phase, lines, ranks)
    timeline = Timeline(blocks, units, plan)
    costs = np.array([[float(n.family in ("forward", "backward")) for n in timeline.graph.nodes]])
    price = timeline.run(costs, explain=True)
    assert price["total_s"] == 2 * (count + pp - 1)
    assert price["pipeline"]["bubble_fraction"] == pytest.approx((pp - 1) / (count + pp - 1))
    assert price["pipeline"]["busy_s"] == [2 * count] * pp
    assert Counter(op for order in plan.orders for op in order if isinstance(op, Exchange)) == dict.fromkeys(
        plan.exchanges, 2
    )
    for side in ("forward", "backward"):
        messages = {(op.left, getattr(op, side)) for op in plan.exchanges if getattr(op, side) is not None}
        assert messages == {(r, m) for r in range(pp - 1) for m in range(count)}


def test_pipeline_groups_are_not_rank_arithmetic():
    ranks = _inventory(3, 4)
    order = [2, 0, 1]
    for r in range(3):
        ranks[r]["mesh"].update(stage=order.index(r), pp=order, pre_process=r == 2, post_process=r == 1)
        ranks[r]["layers"][0].update(global_index=order.index(r))
    ranks[1]["model"]["num_hidden_layers"] = 4
    ranks[1]["layers"].append(dict(ranks[1]["layers"][0], index=1, global_index=3))
    for rank in ranks:
        rank["model"]["num_hidden_layers"] = 4
    assert validate_inventory(ranks, ranks[0]["deployment"]) == (0, 0, 0)
    assert {op.members for op in Pipeline(ranks, 4).exchanges} == {(2, 0), (0, 1)}
    ranks[1]["layers"][1]["global_index"] = 1
    with pytest.raises(ValueError, match="cover"):
        validate_inventory(ranks, ranks[0]["deployment"])


def test_pipeline_physical_device_must_be_unambiguous():
    ranks = _inventory(2, 3)
    ranks[1]["mesh"]["pipeline_device"] = ranks[0]["mesh"]["pipeline_device"]
    with pytest.raises(ValueError, match="GPU binding"):
        validate_inventory(ranks, ranks[0]["deployment"])


def test_real_order_mapping_prices_and_shape_reuse(tmp_path):
    program = _program(tmp_path)
    left = program.lower(_rows(8))
    step = program.lower(_rows(12))
    assert left.timeline is step.timeline
    assert step.coverage["link_methods"] == {"interpolated": 3}
    assert step.estimate()["total_s"] > left.estimate()["total_s"]
    result = step.inspect()
    assert len(result["nodes"]) == len(step.graph(0).nodes)
    links = [n for n in result["nodes"] if "tensors" in n]
    assert sorted(n["family"] for n in links) == ["pp_backward", "pp_duplex", "pp_forward"]
    assert all(len(n["arrivals"]) == 2 for n in links)
    assert all(t["bytes"] == 192 for n in links for t in n["tensors"] if t)
    assert all(n["duration_s"] < 0.002 for n in links)
    assert list(result["events"].values()) == sorted(result["events"].values())
    assert step.reprice({"pp_duplex": 2.0})["total_s"] > result["total_s"]
    example = step.estimate(explain=True)["example"]
    assert step.scenario(example["trial"]).device_s == pytest.approx(example["total_s"])
    mesh = TrainingParallelism(pp=2)
    assert ProgramLatency(program).predict(TrainingWorkload((12, 12), 1), mesh) == pytest.approx(result["total_s"])
    with pytest.raises(MissingTrainingPrices) as failure:
        ProgramLatency(program).predict(TrainingWorkload((18, 18), 1), mesh)
    assert {"calibration", "pipeline"} <= {r["kind"] for r in failure.value.requests}


def test_supplement_boundaries_and_links_require_independent_matching_pairs(tmp_path):
    program = _program(tmp_path)
    rows = _rows(24)
    gaps = program.lower(rows).requests
    transport = [g for g in gaps if g["kind"] == "pipeline"]
    assert len(transport) == 3
    clean = tmp_path / "cal"
    with pytest.raises(ValueError, match="reused"):
        add_boundaries(program, gaps, clean)
    for r in (0, 1):
        path = clean / f"windows-{r}.json"
        record = json.loads(path.read_text())
        record["steps"] = [_sample(r, 24, 1, clean=True, offset=20000)]
        _write(path, record)
    partial = add_boundaries(program, transport[:1], clean)
    assert len(partial.data["pipeline"]["samples"]) == len(program.data["pipeline"]["samples"]) + 1
    assert partial.data["prices"] == program.data["prices"]
    assert not partial.predict(rows)["complete"]
    with pytest.raises(ValueError, match="No new"):
        add_boundaries(program, [dict(transport[0], first_receive="unknown")], clean)
    complete = add_boundaries(program, gaps, clean)
    assert complete.lower(rows).coverage["link_methods"] == {"exact": 3}
    assert complete.predict(rows)["complete"]
    assert not program.predict(rows)["complete"]
    assert complete.predict(_rows(8))["total_s"] == program.predict(_rows(8))["total_s"]


def test_legacy_clean_windows_do_not_suffice_for_pp(tmp_path):
    native, clean = _capture(tmp_path)
    path = clean / "windows-0.json"
    record = json.loads(path.read_text())
    record.pop("pipeline_binding")
    _write(path, record)
    with pytest.raises(ValueError, match="timing inventory"):
        compile_program(native, clean)


def test_independent_monotone_wire_widths_preserve_joint_trials(tmp_path):
    a = _program(tmp_path / "a", 80)
    b = _program(tmp_path / "b", 128)
    library = TrainingLibrary([a, b])
    p = library.select(_rows(8, width=96))
    result = p.lower(_rows(8, width=96))
    assert a.lower(_rows(8, width=80)).timeline is result.timeline is b.lower(_rows(16, width=128)).timeline
    assert a.topology == p.topology == b.topology
    assert a.identity != p.identity != b.identity
    assert all(p.units[key] is part for key, part in a.units.items())
    assert p.surfaces is not a.surfaces and p.cache is not a.cache
    assert p.data == interpolate_width(a, b, 96).data
    assert result.estimate()["complete"]
    assert result.estimate()["total_s"] == pytest.approx(
        (2 * a.predict(_rows(8, width=80))["total_s"] + b.predict(_rows(8, width=128))["total_s"]) / 3
    )
    assert all(t["shape"][1] == 96 for n in result.inspect()["nodes"] for t in n.get("tensors", ()) if t)


def test_routed_layers_keep_their_individual_expert_partition_and_mass():
    from srl.cost.training.megatron.program.layout import StepLayout
    from srl.cost.training.megatron.program.routing import Routing

    owners = (([0, 2], [1]), ([1], [0, 2, 3]), ([1, 2], [0]))
    ranks = [
        dict(
            mesh=dict(tp=[r], ep=[0, 1]),
            layers=[
                dict(index=i, total_experts=sum(map(len, split)), experts=split[r], top_k=1)
                for i, split in enumerate(owners)
            ],
        )
        for r in range(2)
    ]
    mean = [0.25, 0.25, 0.5, 0.125, 0.5, 0.25, 0.125, 0.5, 0.25, 0.25]
    prior = dict(
        features=[{"A": 1.0}],
        mean=mean,
        weights=[[0.25, -0.25, 0, 0, 0.375, -0.25, -0.125, 0, 0, 0]],
        penalty=0,
    )
    router = Routing(dict(ranks=ranks, route_prior=[prior]))
    query = StepLayout((
        dict(microbatches=[dict(token_rows=8, token_histogram={"A": 8})]),
        dict(microbatches=[dict(token_rows=16, token_histogram={"new": 16})]),
    ))
    factors, transfers, source = router.forecast(query, 0)
    assert source == "histogram"
    np.testing.assert_array_equal(transfers[0, 0], [[8, 0], [12, 4]])
    np.testing.assert_array_equal(transfers[0, 1], [[7, 1], [8, 8]])
    np.testing.assert_array_equal(transfers[0, 2], [[4, 4], [8, 8]])
    assert factors[0, 0] == pytest.approx(20 / 18)
    assert factors[1, 1] == pytest.approx(9 / 12)
    assert factors[0, 2] == factors[1, 2] == 1.0


def test_unseen_rectangular_widths_never_require_relowering(tmp_path, monkeypatch):
    from srl.cost.training.megatron.program import runtime

    base = _program(tmp_path / "a", 4)
    library = TrainingLibrary([base, _program(tmp_path / "b", 8)])

    def forbidden(*args, **kwargs):
        pytest.fail("Resolving a new symbolic width attempted to lower a unit.")

    monkeypatch.setattr(runtime, "lower_unit", forbidden)
    for width, length in ((4, 8), (6, 12), (8, 8), (7, 16), (5, 12)):
        rows = _rows(length, width=width)
        p = library.select(rows)
        assert p.topology == base.topology
        assert p.predict(rows)["complete"]
        assert not p.timelines
        assert p.schedules is base.schedules
    assert len(base.schedules) == 1
    assert library.evaluate([_rows(8, width=6, count=4)])["complete"]


def test_longer_schedule_reuses_a_middle_position_without_breaking_joint_trials():
    ranks = _inventory(2, 4)
    block = next(b for b in schedule(4) if b.unit == "forward")
    unit = lower_unit(block.phase, [[dict(op="forward", layer=-1)]] * 2, ranks)
    geometry = [(8, 1, 8, 64)] * 2
    spec = dict(
        names=[node.name for node in unit.graph.nodes],
        samples=[
            dict(step=j, micro=i, geometry=geometry, seconds=[10 * j + i, 10 * j + 2 * i])
            for j in range(3)
            for i in (1, 2)
        ],
    )
    panel = PriceSurface("test", block, unit, spec, 3)
    assert panel.quote(geometry, micro=1)[0].tolist() == [[1, 2], [11, 12], [21, 22]]
    entry = next(b for b in schedule(17) if b.unit == "forward" and b.index == 15)
    assert panel.quote(geometry, micro=entry.index)[2] == "absent"
    position = price_position(entry, 17, 4)
    assert position == 2
    assert panel.quote(geometry, micro=position)[0].tolist() == [[2, 4], [12, 14], [22, 24]]
    spec["samples"].append(spec["samples"][0])
    with pytest.raises(ValueError, match="Duplicate microbatch"):
        PriceSurface("test", block, unit, spec, 3)


def test_pipeline_prices_validate_trials_and_transport(tmp_path):
    program = _program(tmp_path)
    for k, value in (("step", -1), ("forward", False)):
        data = deepcopy(program.data)
        data["pipeline"]["samples"][0][k] = value
        with pytest.raises(ValueError, match="trial"):
            TrainingProgram(data)
    data = deepcopy(program.data)
    data["pipeline"]["samples"].append(data["pipeline"]["samples"][0])
    with pytest.raises(ValueError, match="Duplicate P2P"):
        TrainingProgram(data)


def test_longer_pipeline_preserves_positions_when_the_price_file_is_reordered(tmp_path):
    p = _program(tmp_path, count=3)
    data = deepcopy(p.data["pipeline"])
    duplex = next(r for r in data["samples"] if r["forward"] == 1)
    data["samples"] = [
        dict(duplex, step=t, forward=m + 1, backward=m, seconds=[1, 1, 10 * t + m + 1])
        for t in (2, 0, 1)
        for m in (1, 0)
    ]
    prices = PipelinePrices(data, p.ranks, 3)
    layout = p.bind(_rows(8, count=4))
    op = Exchange(0, 1, 3, 2)
    assert prices._lookup(op, prices.describe(op, layout)) == (None, "absent")
    columns, gaps, methods = prices.quote(p.identity, Pipeline(p.ranks, 4), layout)
    assert {gap["block"] for gap in gaps.values()} == {"pp_forward", "pp_backward"}
    assert methods == {"exact": 2, "reused": 1, "absent": 2}
    assert [panel[:, 2].tolist() for panel in columns] == [[1, 11, 21], [2, 12, 22], [2, 12, 22]]


def test_pipeline_positions_isolate_exact_prices_and_interpolation_endpoints(tmp_path):
    program = _program(tmp_path, count=4)
    data = deepcopy(program.data)
    samples = data["pipeline"]["samples"]
    samples[:] = [s for s in samples if not (s["forward"] == 2 and s["step"] == 0)]
    partial = TrainingProgram(data)
    for length, method in ((8, "exact"), (12, "interpolated")):
        result = partial.predict(_rows(length, count=4), allow_approximation=True)
        assert not result["complete"] and result["total_s"] is None
        assert result["coverage"]["link_methods"] == {method: 4, "absent": 1}
        (gap,) = result["unpriced"]
        assert (gap["kind"], gap["forward"], gap["backward"]) == ("pipeline", 2, 1)
        assert [t["shape"][0] for t in gap["tensors"]] == [length, length]
    assert partial.predict(_rows(16, count=4)) == program.predict(_rows(16, count=4))


def test_supplement_prices_only_the_requested_exchange_at_equal_shapes(tmp_path):
    program = _program(tmp_path, count=4)
    data = deepcopy(program.data)
    samples = data["pipeline"]["samples"]
    samples[:] = [s for s in samples if not (s["forward"] in (1, 2) and s["step"] == 0)]
    partial = TrainingProgram(data)
    rows = _rows(8, count=4)
    gaps = partial.lower(rows).requests
    assert [(g["forward"], g["backward"]) for g in gaps] == [(1, 0), (2, 1)]
    assert gaps[0]["id"] != gaps[1]["id"]
    for rank in (0, 1):
        path = tmp_path / "cal" / f"windows-{rank}.json"
        record = json.loads(path.read_text())
        record["steps"] = [_sample(rank, 8, 1, clean=True, offset=20000, count=4)]
        _write(path, record)
    repaired = add_boundaries(partial, gaps[1:], tmp_path / "cal")
    assert repaired.lower(rows).requests == gaps[:1]
    assert len(repaired.data["pipeline"]["samples"]) == len(samples) + 1
    complete = add_boundaries(partial, gaps, tmp_path / "cal")
    assert complete.predict(rows) == program.predict(rows)


def test_pipeline_position_reuse_selects_the_call_before_its_payload(tmp_path):
    program = _program(tmp_path, count=4)
    rows = _rows(12, count=6)
    assert program.lower(rows).coverage["link_methods"] == {"interpolated": 4, "reused_interpolated": 3}
    rows = _rows(8, count=6)
    for rank in rows:
        rank["microbatches"][4].update(lengths=[15], attention_lengths=[16], token_rows=16)
    result = program.predict(rows)
    assert not result["complete"]
    assert result["coverage"]["link_methods"] == {"exact": 4, "absent": 2, "reused": 1}
    assert {(g["forward"], g["backward"]) for g in result["unpriced"]} == {(3, 2)}
    assert {tuple(t["shape"][0] for t in g["tensors"]) for g in result["unpriced"]} == {(16, 8), (8, 16)}


def test_pipeline_positions_align_drains_and_keep_unseen_directions_missing():
    assert exchange_position(Exchange(0, 1, None, 0), 2, 4) == Exchange(0, 1, None, 2)
    assert exchange_position(Exchange(0, 1, None, 1), 2, 4) == Exchange(0, 1, None, 3)
    assert exchange_position(Exchange(0, 1, 7, 4), 8, 4) == Exchange(0, 1, 3, 0)
    assert exchange_position(Exchange(0, 1, 7, 4), 8, 3) is None
    assert exchange_position(Exchange(0, 1, 2, None), 4, 2) is None
    assert exchange_position(Exchange(0, 1, None, 1), 4, 2) is None


def test_missing_duplex_in_the_calibration_schedule_requires_a_longer_capture(tmp_path):
    program = _program(tmp_path, count=1)
    gaps = program.lower(_rows(8, count=2)).requests
    (wire,) = [gap for gap in gaps if gap["kind"] == "pipeline"]
    assert (wire["forward"], wire["backward"]) == (1, 0)
    assert wire["reason"] == "unobserved_exchange" and wire["num_microbatches"] == 2
    with pytest.raises(ValueError, match="Calibrate a pipeline schedule"):
        add_boundaries(program, [wire], tmp_path / "cal")


def test_width_interpolation_cannot_move_a_repeated_duplex_to_an_earlier_position(tmp_path):
    left = _program(tmp_path / "left", width=1, count=4)
    data = deepcopy(_program(tmp_path / "right", width=3, count=4).data)
    rows = data["pipeline"]["samples"]
    rows[:] = [row for row in rows if row["forward"] != 3]
    bank = TrainingLibrary([left, TrainingProgram(data)])
    result = bank.evaluate([_rows(8, width=2, count=6)])
    assert not result["complete"] and result["total_s"] is None
    assert result["steps"][0]["coverage"]["link_methods"] == {"exact": 3, "absent": 3, "reused": 1}
    (gap,) = result["requests"]
    assert (gap["forward"], gap["backward"]) == (3, 2)
    assert all(t["shape"] == [8, 2, 8] for t in gap["tensors"])


@pytest.mark.parametrize("damage", ["shape", "missing", "peer", "direction", "schedule", "tied"])
def test_corrupt_capture_cannot_produce_total(tmp_path, damage):
    native, clean = _capture(tmp_path)
    name = native / "rank-1-step-0.json.gz"
    with gzip.open(name, "rt") as f:
        row = json.load(f)
    if damage == "shape":
        row["pipeline"][0]["forward"]["bytes"] += 2
    if damage == "missing":
        row["pipeline"].pop()
    if damage == "peer":
        row["pipeline"][0]["peer"] = 1
    if damage == "direction":
        row["pipeline"][0]["backward"] = row["pipeline"][0]["forward"]
    if damage == "schedule":
        row["windows"][3]["micro"] = 1
    if damage == "tied":
        for r in (0, 1):
            path = native / f"inventory-{r}.json"
            inventory = json.loads(path.read_text())
            inventory["mesh"]["tied"] = True
            _write(path, inventory)
    _write(name, row)
    with pytest.raises(ValueError):
        compile_program(native, clean)


def test_symbolic_bindings_share_only_invariant_width_data(tmp_path):
    a = _program(tmp_path / "a", 4)
    b = _program(tmp_path / "b", 8)
    middle = interpolate_width(a, b, 6)
    for name, spec in middle.specs.items():
        assert spec["lines"] is a.specs[name]["lines"]
        assert spec["axes"] is not a.specs[name]["axes"]
    assert a.data["deployment"]["micro_batch_size"] == 4
    assert a.ranks[0]["deployment"]["micro_batch_size"] == 4
    full = a.lower(_rows(8, width=4))
    rows = _rows(8, width=4)
    for rank in rows:
        rank["microbatches"].pop()
    single = a.lower(rows)
    assert full.coverage["topology"] == single.coverage["topology"] == a.topology
    assert full.coverage["schedule_id"] != single.coverage["schedule_id"]
    assert not single.requests and single.estimate()["complete"]


def test_all_pipeline_directions_and_schedule_entries():
    for pp in range(2, 17):
        for count in range(1, 20):
            plan = Pipeline(_inventory(pp, count), count)
            assert len(plan.positions) == 4 * count + 3
            for rank in range(pp):
                entries = [x for x in plan.sequence(rank) if not isinstance(x, Exchange)]
                assert Counter(entries) == Counter(plan.entries)
            for side in ("forward", "backward"):
                sent = [(op.left, getattr(op, side)) for op in plan.exchanges if getattr(op, side) is not None]
                assert sorted(sent) == [(r, m) for r in range(pp - 1) for m in range(count)]


def _async_unit(ranks):
    nodes, ends = [], []
    for r in range(ranks):
        compute = Stream("compute", r)
        side = Stream("async", r)
        phase = Phase.FORWARD
        start, issue, end = (f"r{r}/{key}" for key in ("start", "issue", "end"))
        nodes.extend((
            KernelNode(start, compute, phase, duration_s=0, family="entry"),
            KernelNode(issue, side, phase, duration_s=0, family="copy", depends_on=(start,)),
            KernelNode(end, compute, phase, duration_s=0, family="exit", depends_on=(issue,)),
        ))
        ends.append(end)
    return ScheduleUnit(ExecutionGraph(tuple(nodes)), (None,) * len(nodes), tuple(ends))


@pytest.mark.parametrize(("pp", "count"), [(1, 1), (1, 8), (2, 1), (4, 2), (4, 4), (4, 9), (2, 65)])
def test_each_visible_clock_matches_expanded_graph(pp, count):
    plan = Pipeline(_inventory(pp, count), count) if pp > 1 else None
    blocks = schedule(count)
    units = {b.unit: _async_unit(pp) for b in blocks}
    compact = ScheduleEvaluator(blocks, units, plan)
    reference = Timeline(blocks, units, plan)
    rng = np.random.default_rng(45)
    prices = [rng.random((3, c.size)) for c in compact.calls] + [rng.random((3, 3)) for _ in compact.links]
    costs = np.concatenate(prices, axis=1)
    if plan:
        costs = costs[:, reference.permutation]
    expected = reference.clocks(costs)
    clocks = compact.clocks(prices)
    index = {n.name: i for i, n in enumerate(reference.graph.nodes)}
    for j, block in enumerate(blocks):
        unit = units[block.unit]
        names = [f"{j}/{block.unit}/{unit.graph.nodes[n].name}" for n in unit.ports.outputs]
        np.testing.assert_allclose(clocks[list(compact.exits[j])], expected[[index[k] for k in names]], atol=1e-12)
    for op, link, parents in compact.links:
        np.testing.assert_allclose(clocks[link], expected[index[op.name]], atol=1e-12)
        for rank in op.members:
            end = index[f"{op.name}/r{rank}"]
            np.testing.assert_allclose(clocks[compact.boundaries[op, rank]], expected[end], atol=1e-12)
    if plan:
        prices[-1][0, 1] = -1
        with pytest.raises(ValueError, match="boundary prices"):
            compact.clocks(prices)


def test_regular_training_does_not_expand_steps(tmp_path, monkeypatch):
    program = _program(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("A normal prediction must not lower or expand an execution graph.")

    from srl.cost.training.megatron.program import runtime, timeline

    monkeypatch.setattr(runtime, "lower_unit", forbidden)
    monkeypatch.setattr(timeline, "assemble_pipeline", forbidden)
    monkeypatch.setattr(timeline, "assemble", forbidden)
    assert program.predict(_rows(12))["complete"]
    assert not program.timelines
    assert program.predict(_rows(12, count=65))["complete"]
    assert program.cache_info()["expanded"] == 0


def test_reused_local_units_cannot_cover_missing_duplex_prices(tmp_path):
    data = deepcopy(_program(tmp_path).data)
    data["pipeline"]["samples"] = [
        s for s in data["pipeline"]["samples"] if s["forward"] is None or s["backward"] is None
    ]
    program = TrainingProgram(data)
    result = program.predict(_rows(8, count=4))
    assert result["total_s"] is None
    assert {gap["kind"] for gap in result["unpriced"]} == {"pipeline"}


def test_clock_cache_preserves_transactions_and_explicit_diagnostics(tmp_path):
    p = _program(tmp_path)
    bound = p.lower(_rows(12))
    summary = bound.estimate()
    info = p.cache_info()
    assert info["expanded"] == 0 and info["transfers"]["misses"] > 0
    assert p.lower(_rows(12, offset=500)).estimate() == summary
    assert p.cache_info()["transfers"]["hits"] > info["transfers"]["hits"]
    explicit = bound.estimate(explain=True)
    assert p.cache_info()["expanded"] == 1
    for key in ("busy_s", "drain_s", "finish_skew_s", "wait_s", "service_s"):
        assert summary["pipeline"][key] == pytest.approx(explicit["pipeline"][key])
    assert bound.reprice({"pp_forward": 2.0})["total_s"] > summary["total_s"]
    assert bound.estimate() == summary
    assert p.lower(_rows(24)).estimate()["total_s"] is None
