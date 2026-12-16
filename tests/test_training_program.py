"""Exercise portable native training calibration, binding, schedule and repair without a GPU."""

import copy
import gzip
import json

import numpy as np
import pytest

from srl.cost.training.base import TrainingParallelism, TrainingWorkload
from srl.cost.training.megatron.program.adapter import MissingTrainingPrices, ProgramLatency, ProgramTrainingCost
from srl.cost.training.megatron.program.blocks import ScheduleEntry, schedule, validate_collectives
from srl.cost.training.megatron.program.calibration import first_visits
from srl.cost.training.megatron.program.cli import main
from srl.cost.training.megatron.program.fit import calibration_identity, compile_program
from srl.cost.training.megatron.program.library import TrainingLibrary
from srl.cost.training.megatron.program.lower import lower_unit
from srl.cost.training.megatron.program.pricing import PriceSurface, joint_scenarios
from srl.cost.training.megatron.program.record import _assign_exchanges, read
from srl.cost.training.megatron.program.runtime import TrainingProgram
from srl.cost.training.megatron.program.supplement import (
    add_boundaries,
    fill_probes,
    price_offload,
    probe_manifest,
    validate_offload_probes,
)
from srl.cost.training.megatron.program.timeline import Timeline
from srl.cost.training.megatron.program.width import interpolate_width


def _layout(size, ident=101, width=1, count=1):
    return [
        dict(
            rank=0,
            replica=0,
            microbatches=[
                dict(
                    lengths=[size - 1] * width,
                    attention_lengths=[size] * width,
                    token_rows=size * width,
                    samples=[f"{ident}/{j}/{k}" for k in range(width)],
                )
                for j in range(count)
            ],
        )
    ]


def _line(block):
    if block.unit == "begin":
        tags = "zero_optimizer zero_buffer"
    elif block.phase == "forward":
        tags = "forward_envelope embedding attention mlp final_norm projection loss reduce_loss"
    elif block.phase == "backward":
        tags = "backward_envelope loss_grad projection_grad final_norm_grad mlp_grad attention_grad embedding_grad"
    elif block.phase == "optimizer":
        tags = "optimizer_update"
    else:
        tags = "finalize_gradients" if block.unit == "finalize_gradients" else "sync"
    return [
        dict(layer=0 if k.startswith(("mlp", "attention")) else -1, op=k, us=i + 1) for i, k in enumerate(tags.split())
    ]


def _write(path, obj):
    with gzip.open(path, "wt") if path.suffix == ".gz" else path.open("w") as stream:
        json.dump(obj, stream)


def _capture(root, size, index, width, count):
    windows, fields = [], {}
    for j, b in enumerate(schedule(count)):
        line = _line(b)
        for i, tag in enumerate(line):
            if tag["op"].endswith("_grad") or tag["op"] in (
                "embedding",
                "attention",
                "mlp",
                "final_norm",
                "projection",
            ):
                for side in ("input", "output") if b.phase == "forward" else ("gradient",):
                    fields[f"{j}/{i}/{side}"] = ["torch.float16", [size, width, 32]]
        windows.append(dict(phase=b.phase, micro=b.index if b.variable else -1, chunks=line))
    row = dict(
        layout=_layout(size, index, width, count)[0],
        routes=[{} for _ in range(count)],
        interfaces=fields,
        windows=windows,
        offload={},
    )
    _write(root / f"rank-0-step-{index}.json.gz", row)


def _clean(root, samples, width=1, count=1):
    root.mkdir()
    _write(root / "program-environment-0.json", read(root.parent / "native" / "inventory-0.json"))
    records = []
    for ident, size, extra in samples:
        windows = []
        for b in schedule(count):
            ms = 0.5 if not b.variable else size * width / 2 + extra
            windows.append(dict(phase=b.phase, micro=b.index if b.variable else -1, pieces=[], local_ms=ms))
        records.append(dict(layout=_layout(size, ident, width, count)[0], windows=windows))
    _write(root / "windows-0.json", dict(rank=0, steps=records, post_update_binding=1))
    return root


def _program(root, width=1, count=1):
    root.mkdir(exist_ok=True)
    config = dict(
        checkpoint="toy",
        optimizer="distributed_adam",
        tp=1,
        dp=1,
        ep=1,
        packing="bshd",
        seq_length=128,
        warmup=0,
        micro_batch_size=width,
        num_microbatches=count,
    )
    rank = dict(
        rank=0,
        model=dict(num_hidden_layers=1, hidden_size=32),
        device="Test",
        cuda="1",
        torch_version="2",
        mesh=dict(tp=[0], dp=[0], ep=[0], replica=0),
        placement=[],
        deployment=config,
        layers=[dict(index=0, attention="package.Attention", mlp="package.MLP")],
    )
    native = root / "native"
    native.mkdir()
    _write(root / "deployment.json", config)
    _write(native / "inventory-0.json", rank)
    _write(native / "program-environment-0.json", rank)
    for i, size in enumerate([8, 16]):
        _capture(native, size, i, width, count)
    timings = _clean(root / "clean", [(2, 8, 0), (3, 16, 0)], width, count)
    return TrainingProgram(compile_program(native, timings))


def _offloaded(root, width=1, *, cpu_nodes=None):
    _program(root, width=width)
    host = dict(
        threads=2, affinity=[0, 1], cpu_nodes=cpu_nodes or {"node0": [0, 1]}, gpu_numa=0, memory_nodes="0",
        cpu_model="Test", gpu_uuid="GPU", local_world_size=1, memory_policy=["bind:0"],
    )
    native, clean = root / "native", root / "clean"
    rank = read(native / "inventory-0.json")
    rank["deployment"]["optimizer_cpu_offload"] = True
    rank["placement"] = [
        dict(buckets=[[[32, "torch.bfloat16", "torch.float32"]]], threads=2, host=host, overlap=False, gpu_params=[])
    ]
    _write(native / "inventory-0.json", rank)
    for folder in (native, clean):
        _write(folder / "program-environment-0.json", dict(rank, optimizer_host=host))
    times = {"0/d2h/0": 0.001, "0/cpu/0": 0.004, "0/h2d/0": 0.002}
    for path in native.glob("rank-*.json.gz"):
        row = read(path)
        row["windows"][-2]["chunks"].append(dict(op="offload/0", layer=-1, us=7000))
        _write(path, dict(row, offload=times))
    p = TrainingProgram(compile_program(native, clean))
    return p, dict(
        identity=p.identity, placement=rank["placement"], rank=0, world=1, gradient_dtype="float32",
        cohort="joint", host=host, samples=[times, {k: 2 * v for k, v in times.items()}],
    )


def test_optimizer_prices_keep_the_measured_host_and_joint_samples(tmp_path):
    program, probe = _offloaded(tmp_path)
    revised = price_offload(program, [probe])
    assert "offload_probes" not in program.data
    assert revised.data["prices"]["forward"] == program.data["prices"]["forward"]
    slots = revised.units["update"].slots
    for original, sample, observation in zip(
        program.data["prices"]["update"]["samples"],
        revised.data["prices"]["update"]["samples"],
        probe["samples"],
        strict=True,
    ):
        for i, slot in enumerate(slots):
            expected = observation[slot.offload] if slot and slot.offload else original["seconds"][i]
            assert sample["seconds"][i] == expected
    for changes in (
        {"affinity": [1]}, {"threads": 4}, {"gpu_numa": 1}, {"memory_policy": ["default"]},
        {"local_world_size": 2}, {"gpu_uuid": "other"}, {"memory_policy": []},
    ):
        with pytest.raises(ValueError, match="host placement"):
            price_offload(program, [dict(probe, host=dict(probe["host"], **changes))])
    for rows in (probe["samples"][:1], probe["samples"] * 2):
        with pytest.raises(ValueError, match="joint probe"):
            price_offload(program, [dict(probe, samples=rows)])
    bad = copy.deepcopy(revised.data)
    bad["offload_probes"][0]["host"]["affinity"] = [1]
    with pytest.raises(ValueError, match="host placement"):
        TrainingProgram(bad)
    path = tmp_path / "clean" / "program-environment-0.json"
    row = read(path)
    row["optimizer_host"]["affinity"] = [1]
    _write(path, row)
    with pytest.raises(ValueError, match="host placement"):
        compile_program(tmp_path / "native", tmp_path / "clean")


def test_optimizer_probes_reject_independent_rank_clocks(tmp_path):
    program, probe = _offloaded(tmp_path)
    ranks = program.ranks * 2
    first = dict(probe, world=2, samples=2)
    second = dict(first, rank=1)
    validate_offload_probes(ranks, [first, second], program.trials)
    for changes in ({"rank": 0}, {"samples": 1}, {"cohort": "other"}, {"world": 1}, {"gradient_dtype": "float16"}):
        with pytest.raises(ValueError, match="joint probe"):
            validate_offload_probes(ranks, [first, dict(second, **changes)], program.trials)


def test_optimizer_probe_reports_cross_node_affinity(tmp_path):
    program, probe = _offloaded(tmp_path, cpu_nodes={"node0": [0], "node1": [1]})
    with pytest.warns(RuntimeWarning, match="migrate across NUMA"):
        assert price_offload(program, [probe]).predict(_layout(12))["complete"]


def test_optimizer_widths_preserve_both_joint_price_sources(tmp_path):
    left, first = _offloaded(tmp_path / "left")
    right, second = _offloaded(tmp_path / "right", width=3)
    second["cohort"] = "upper"
    for observation in second["samples"]:
        observation["0/cpu/0"] *= 3
    a = price_offload(left, [first])
    b = price_offload(right, [second])
    for lower, upper in ((a, b), (left, b), (a, right)):
        p = TrainingLibrary([lower, upper]).select(_layout(12, width=2))
        expected = [
            source.predict(_layout(12, width=source.config["micro_batch_size"]))["phase_max_rank_s"]["optimizer"]
            for source in (lower, upper)
        ]
        assert p.predict(_layout(12, width=2))["phase_max_rank_s"]["optimizer"] == pytest.approx(np.mean(expected))
        assert "offload_probes" not in p.data
        assert p.data["width_offload_probes"] == [source.data.get("offload_probes") for source in (lower, upper)]
    replacement = dict(first, identity=p.identity, samples=first["samples"] * 2)
    updated = price_offload(p, [replacement])
    assert "width_offload_probes" not in updated.data
    assert updated.data["offload_probes"][0]["samples"] == p.trials
    broken = copy.deepcopy(p.data)
    broken["width_offload_probes"][0][0]["host"]["threads"] += 1
    with pytest.raises(ValueError, match="host placement"):
        TrainingProgram(broken)
    second["gradient_dtype"] = "bfloat16"
    with pytest.raises(ValueError, match="gradient"):
        interpolate_width(a, price_offload(right, [second]), 2)


def _expected(size, width=1, count=1, upper=16):
    # Native intervals are weighted 1..8 and 1..7. Attention and its gradient
    # interpolate on the number of attention pairs instead of total token rows.
    pairs = (size**2 - (upper - 8) ** 2) / (upper**2 - (upper - 8) ** 2)
    attention_delta = ((upper - 8 + pairs * 8) - size) / 2 * (3 / 36 + 6 / 28)
    variable = (size + attention_delta) * width * count
    return (variable + (2 * count + 3) * 0.5) / 1000


def test_native_pipeline_and_exposure(tmp_path):
    p = _program(tmp_path)
    bound = p.lower(_layout(12))
    result = bound.estimate(explain=True)
    assert result["total_s"] == pytest.approx(_expected(12))
    assert result["coverage"]["tensor_interfaces"] == 16
    for v in result["critical_s"].values():
        assert sum(v.values()) == pytest.approx(result["total_s"])
    times = [bound.scenario(i).device_s for i in range(len(bound.costs))]
    assert np.average(times, weights=bound.weights) == pytest.approx(result["total_s"])
    assert bound.reprice({"attention": 0.5})["total_s"] < result["total_s"]
    with pytest.raises(ValueError):
        bound.reprice({"missing": 0.5})
    example = bound.inspect(0)
    assert example["events"]["training_done"] == pytest.approx(example["trial_s"])
    assert next(n for n in example["nodes"] if n["family"] == "attention")["input"][1] == [12, 1, 32]
    assert p.predict(_layout(12))["total_s"] == pytest.approx(result["total_s"])


def test_probe_only_declared_holes_and_simulator(tmp_path):
    p = _program(tmp_path)
    data = copy.deepcopy(p.data)
    group = data["prices"]["forward"]
    orig = group["samples"][0]["seconds"][2]
    group["samples"][0]["seconds"][2] = None
    q = TrainingProgram(data)
    gaps = q.evaluate([_layout(8), _layout(12)])
    assert gaps["total_s"] is None and len(gaps["requests"]) == 1
    manifest = probe_manifest(q, gaps["requests"])
    key = manifest["probes"][0]["id"]
    evidence = dict(manifest=manifest, samples={key: [[orig]]})
    repaired = fill_probes(q, gaps["requests"], evidence)
    assert repaired.data == p.data
    assert q.lower(_layout(8)).requests
    with pytest.raises(ValueError):
        q.lower(_layout(8)).graph(0)
    with pytest.raises(ValueError):
        fill_probes(repaired, gaps["requests"], evidence)
    q.save(tmp_path / "missing.json.gz")
    cost = ProgramTrainingCost.from_artifact(tmp_path / "missing.json.gz")
    with pytest.raises(MissingTrainingPrices) as failure:
        cost.estimate(TrainingWorkload((8,), 1), TrainingParallelism())
    assert failure.value.requests == gaps["requests"]


def test_independent_structural_witness_and_tampering(tmp_path):
    p = _program(tmp_path)
    src = tmp_path / "native"
    witness = tmp_path / "witness"
    witness.mkdir()
    _write(witness / "inventory-0.json", read(src / "inventory-0.json"))
    _capture(witness, 12, 0, 1, 1)
    f = witness / "rank-0-step-0.json.gz"
    row = read(f)
    with pytest.raises(ValueError, match="reused"):
        p.verify_structure(witness)
    row["layout"] = _layout(12, 200)[0]
    for window in row["windows"]:
        for chunk in window["chunks"]:
            chunk.pop("us")
    _write(f, row)
    assert p.verify_structure(witness)[0]["tensor_interfaces"] == 16
    row["interfaces"]["1/2/input"][1][0] = 10
    _write(f, row)
    with pytest.raises(ValueError, match="tensor interfaces"):
        p.verify_structure(witness)
    row["windows"][1]["chunks"].pop(2)
    _write(f, row)
    with pytest.raises(ValueError, match="Missing forward"):
        p.verify_structure(witness)


def test_count_changes_only_invocations_and_the_price_coordinates(tmp_path):
    two = _program(tmp_path / "two", count=2)
    four = _program(tmp_path / "four", count=4)
    assert two.topology == four.topology
    assert two.identity != four.identity
    bank = TrainingLibrary([two, four])
    assert (
        two.units.keys()
        == two.data["prices"].keys()
        == {
            "begin",
            "forward",
            "after_forward",
            "backward",
            "after_backward",
            "finalize_gradients",
            "update",
            "finish",
        }
    )
    assert all(two.units[key] is four.units[key] for key in two.units)
    assert bank.select(_layout(8, count=4)) is four
    count_ids = set()
    for count in (1, 2, 3, 4, 8, 16):
        result = two.predict(_layout(12, count=count))
        assert result["complete"]
        assert result["total_s"] == pytest.approx(_expected(12, count=count))
        assert result["coverage"]["topology"] == four.topology
        assert result["coverage"]["calibrated_microbatches"] == 2
        count_ids.add(result["coverage"]["schedule_id"])
        families = result["families"]
        assert families["mlp"] == families["mlp_grad"] == count
        assert families["finalize_gradients"] == families["optimizer_update"] == 1
    assert not two.timelines and len(count_ids) == 6


def test_probe_repairs_only_a_missing_position_without_repricing_other_calls(tmp_path):
    p = _program(tmp_path, count=2)
    data = copy.deepcopy(p.data)
    sample = next(s for s in data["prices"]["forward"]["samples"] if s["geometry"][0][2] == 8 and s["micro"] == 1)
    original = sample["seconds"][2]
    sample["seconds"][2] = None
    broken = TrainingProgram(data)
    assert broken.predict(_layout(8, count=1))["complete"]
    gaps = broken.evaluate([_layout(8, count=4)])["requests"]
    assert len(gaps) == 1 and gaps[0]["micro"] == 1 and gaps[0]["kind"] == "operator"
    with pytest.raises(ValueError, match="anchor is absent"):
        probe_manifest(broken, [dict(gaps[0], micro=None)])
    manifest = probe_manifest(broken, gaps)
    probe = manifest["probes"][0]
    assert probe["micro"] == 1
    repaired = fill_probes(broken, gaps, dict(manifest=manifest, samples={probe["id"]: [[original]]}))
    assert repaired.data == p.data


def test_position_keeps_its_own_length_anchors_and_trial_weights(tmp_path):
    p = _program(tmp_path, count=2)
    block = ScheduleEntry("forward", "forward", 0)
    spec = copy.deepcopy(p.data["prices"]["forward"])
    anchor = spec["samples"][0]
    samples = []
    for pos, size, trial, cost in ((0, 8, 0, 1), (0, 8, 3, 2), (0, 8, 4, 3), (1, 16, 1, 4)):
        geometry = [(size, 1, size, size**2)]
        samples.append(dict(step=trial, micro=pos, geometry=geometry, seconds=[cost] * len(anchor["seconds"])))
    spec["samples"] = list(reversed(samples))
    args = p.identity, block, p.units[block.unit], spec, 6
    panel = PriceSurface(*args)
    short, long = samples[0]["geometry"], samples[-1]["geometry"]
    assert panel.quote(short, micro=0)[0][:, 0].tolist() == [1, 2, 3, 1, 2, 3]
    assert panel.quote(long, micro=0)[2] == "absent"
    assert panel.quote(long, micro=1)[2] == "exact_anchor"
    assert panel.quote(short, micro=1)[1][0]["micro"] == 1
    linked = PriceSurface(*args, pipeline=True)
    assert linked.quote(short, micro=0)[0][:, 0].tolist() == [1, 2, 3, 2, 3, 3]
    spec["samples"][0].pop("micro")
    with pytest.raises(ValueError, match="Invalid trial or microbatch"):
        PriceSurface(*args)


def test_thd_packing_cannot_borrow_a_final_position_price(tmp_path):
    data = copy.deepcopy(_program(tmp_path, count=2).data)
    data["deployment"].update(packing="thd", alignment=1)
    data["ranks"][0]["deployment"] = data["deployment"]
    data["identity"] = calibration_identity(data)
    for key in ("forward", "backward"):
        for sample in data["prices"][key]["samples"]:
            if sample["micro"] == 1:
                size = sample["geometry"][0][0]
                sample["geometry"] = [(size, 2, size // 2, size**2 // 2)]
    program = TrainingProgram(data)

    def packed(count):
        rows = _layout(8, count=count)
        for i, batch in enumerate(rows[0]["microbatches"]):
            lengths = [4, 4] if i % 2 else [8]
            batch.update(lengths=lengths, attention_lengths=lengths, samples=[f"{i}/{k}" for k in range(len(lengths))])
        return rows

    assert program.predict(packed(2))["complete"]
    for approximate in (False, True):
        result = program.predict(packed(4), allow_approximation=approximate)
        assert not result["complete"] and result["total_s"] is None
        assert {(g["block"], g["micro"]) for g in result["unpriced"]} == {("forward", 0), ("backward", 0)}
        assert all(g["kind"] == "calibration" and g["geometry"][0][1] == 2 for g in result["unpriced"])


def test_legacy_roles_require_rebuilding_from_independent_records():
    with pytest.raises(ValueError, match="Rebuild.*megatron.program.v2"):
        TrainingProgram({"schema": "megatron.program.v1"})


@pytest.mark.parametrize("bad_sync", [False, True])
def test_reuse_rejects_changed_launches_and_early_finalization(tmp_path, bad_sync):
    _program(tmp_path, count=2)
    native = tmp_path / "native"
    path = native / "rank-0-step-0.json.gz"
    row = read(path)
    if bad_sync:
        row["windows"][4]["chunks"][0]["op"] = "finalize_gradients"
    else:
        row["windows"][5]["chunks"].append(dict(op="extra", us=1, layer=-1))
    _write(path, row)
    with pytest.raises(ValueError, match="Gradient finalization" if bad_sync else "dependency order"):
        compile_program(native, tmp_path / "clean")


def test_width_and_dynamic_accumulation(tmp_path):
    a = _program(tmp_path / "one")
    b = _program(tmp_path / "four", 4)
    c = _program(tmp_path / "acc", 2, 3)
    bank = TrainingLibrary([a, b, c])
    x = TrainingLibrary([a, b]).select(_layout(12, width=2))
    assert x.data["width_sources"][1]["width"] == 4
    bound = x.lower(_layout(12, width=2))
    assert bound.estimate()["total_s"] == pytest.approx(_expected(12, 2))
    assert next(n for n in bound.inspect()["nodes"] if n["family"] == "attention")["input"][1] == [12, 2, 32]
    expanded = _layout(12, width=2, count=5)
    assert bank.select(expanded) is c
    r = bank.evaluate([expanded])["steps"][0]
    assert r["families"]["optimizer_update"] == 1 and r["families"]["mlp_grad"] == 5
    assert r["total_s"] == pytest.approx(_expected(12, 2, 5))
    assert not bank.evaluate([_layout(12, width=5)])["complete"]
    assert bank.select(_layout(12, width=2)) is c
    with pytest.raises(ValueError):
        interpolate_width(a, b, 6)
    with pytest.raises(ValueError):
        TrainingLibrary([a, a])


@pytest.mark.parametrize("missing", [set(), {1}, {0, 1}])
def test_width_interpolation_requires_shared_lengths_at_each_position(tmp_path, missing):
    def source(width):
        data = copy.deepcopy(_program(tmp_path / str(width), width=width, count=2).data)
        for key in ("forward", "backward"):
            for sample in data["prices"][key]["samples"]:
                # Each phase costs 10 ms during accumulation and 50 ms on the final pass.
                scale = (0.050 if sample["micro"] == 1 else 0.010) / sum(sample["seconds"])
                sample["seconds"] = [x * scale for x in sample["seconds"]]
                if width == 3 and sample["micro"] in missing:
                    length = sample["geometry"][0][2] + 4
                    sample["geometry"] = [(width * length, width, length, width * length**2)]
        return TrainingProgram(data)

    model = ProgramLatency(TrainingLibrary([source(1), source(3)]), allow_approximation=True)

    def milliseconds(width, count):
        return 1000 * model.predict(TrainingWorkload((16,) * (width * count), width), TrainingParallelism())

    for count, expected in ((2, 123.5), (4, 165.5), (8, 249.5)):
        for width in (1, 3):
            assert milliseconds(width, count) == pytest.approx(expected)
        if not missing:
            assert milliseconds(2, count) == pytest.approx(expected)
            continue
        with pytest.raises(MissingTrainingPrices) as exc:
            milliseconds(2, count)
        gaps = exc.value.requests
        assert {(g["block"], g["micro"]) for g in gaps} == {
            (key, pos) for key in ("forward", "backward") for pos in missing
        }
        assert all(g["kind"] == "calibration" and g["reason"] == "no_common_length" for g in gaps)


def test_width_interpolation_only_needs_prices_at_the_selected_lengths(tmp_path):
    left = _program(tmp_path / "one", width=1, count=2)
    data = copy.deepcopy(_program(tmp_path / "three", width=3, count=2).data)
    rows = data["prices"]["forward"]["samples"]
    point = next(s for s in rows if s["micro"] == 1 and s["geometry"][0][2] == 16)
    point["seconds"][2] = None
    bank = TrainingLibrary([left, TrainingProgram(data)])
    short = bank.evaluate([_layout(8, width=2, count=2)])
    assert short["total_s"] == pytest.approx(_expected(8, 2, 2))
    for length in (12, 16):
        result = bank.evaluate([_layout(length, width=2, count=2)])
        assert not result["complete"] and result["total_s"] is None
        (gap,) = result["requests"]
        assert (gap["kind"], gap["block"], gap["micro"]) == ("operator", "forward", 1)


def test_width_binding_is_shared_across_compatible_microbatch_counts(tmp_path):
    bank = TrainingLibrary([_program(tmp_path / str(w), w, 3) for w in (2, 4)])
    rows = [_layout(size, width=3, count=n) for size, n in ((8, 2), (12, 3), (16, 5))]
    bound = [bank.select(row) for row in rows]
    assert bound[0] is bound[1] is bound[2]
    result = bank.evaluate(rows)
    assert result["complete"]
    assert len({item["coverage"]["schedule_id"] for item in result["steps"]}) == 3
    assert not bound[0].timelines


def _compiled_width(root, width, change=None):
    _program(root, width)
    capture = root / "compiler"
    capture.mkdir()
    rank = read(root / "native/inventory-0.json")
    _write(capture / "program-environment-0.json", rank)

    def node(name, op, target, inputs=(), args=(), value=None):
        return dict(name=name, op=op, target=target, inputs=inputs, args=args, kwargs={}, writes=[], value=value)

    batch = {"node": "batch"}
    shape = dict(dtype="float32", shape=["1" if width == 1 else "s7", "32"])
    x = "x" if width == 1 else "x_1"
    rows = [] if width == 1 else [node("batch", "placeholder", "batch")]
    rows.append(node(x, "placeholder", x, value=shape))
    inputs = [x] if width == 1 else [x, "batch"]
    args = [{"node": x}, [1 if width == 1 else batch, 32]]
    rows.append(node("view", "call_function", "aten::view", inputs, args, shape))
    output = {"node": "view"}
    fwd = [output] if width == 1 else [output, batch]
    bwd = [output] if width == 1 else [None, output]
    phases = dict(
        forward=[rows + [node("out", "output", "output", [v["node"] for v in fwd], [fwd])]],
        backward=[rows + [node("out", "output", "output", ["view"], [bwd])]],
    )
    if change:
        change(rows[-1])
    _write(capture / "capture-0.json", dict(rank, compiler={"package.Attention.norm": phases}))
    return TrainingProgram(compile_program(root / "native", root / "clean", capture))


def test_singleton_width_preserves_dynamic_compiler_origins(tmp_path):
    lo = _compiled_width(tmp_path / "one", 1)
    hi = _compiled_width(tmp_path / "four", 4)
    assert lo.ranks[0]["compiler"] != hi.ranks[0]["compiler"]
    result = TrainingLibrary([lo, hi]).select(_layout(12, width=2))
    assert all(result.units[k] is v for k, v in hi.units.items())
    assert result.ranks[0]["compiler"] == hi.ranks[0]["compiler"]
    assert result.ranks[0]["compiler_graphs"] == hi.ranks[0]["compiler_graphs"]
    assert result.lower(_layout(12, width=2)).estimate()["total_s"] == pytest.approx(_expected(12, 2))
    native = _program(tmp_path / "native_only", 4)
    fallback = interpolate_width(lo, native, 2)
    assert all(fallback.units[k] is v for k, v in native.units.items())
    assert not {"compiler", "compiler_graphs", "singleton_fx"} & fallback.ranks[0].keys()
    assert fallback.evaluate([_layout(12, width=2)])["complete"]
    assert "compiler" in lo.ranks[0]
    legacy = copy.deepcopy(hi)
    legacy.ranks[0].pop("singleton_fx")
    with pytest.raises(ValueError, match="Different compiler"):
        interpolate_width(lo, legacy, 2)


@pytest.mark.parametrize(
    "change",
    [
        lambda row: row.update(target="aten::expand"),
        lambda row: row.update(writes=[row["inputs"][0]]),
        lambda row: row["args"][1].reverse(),
        lambda row: row["kwargs"].update(alpha={"node": "batch"}),
        lambda row: row["value"].update(dtype="bfloat16"),
    ],
)
def test_singleton_width_cannot_hide_a_different_operator_or_dependency(tmp_path, change):
    lo = _compiled_width(tmp_path / "one", 1)
    hi = _compiled_width(tmp_path / "three", 3, change)
    with pytest.raises(ValueError, match="Different compiler"):
        interpolate_width(lo, hi, 2)


def test_extend_and_ordered_new_shape_cost(tmp_path):
    p = _program(tmp_path)
    workload = [_layout(20)] * 2
    gaps = p.evaluate(workload)
    assert len(gaps["requests"]) == 2
    evidence = _clean(tmp_path / "more", [(20, 24, 0)])
    q = add_boundaries(p, gaps["requests"], evidence)
    assert q.evaluate(workload)["total_s"] == pytest.approx(2 * _expected(20, upper=24))
    assert not p.evaluate(workload)["complete"]
    visits = _clean(tmp_path / "visits", [(21, 20, 1), (22, 20, 0), (23, 20, 0)])
    enriched = first_visits(q, visits)
    assert enriched.evaluate(workload, track_visits=True)["total_s"] == pytest.approx(
        2 * _expected(20, upper=24) + 0.002
    )
    assert enriched.evaluate(workload)["total_s"] == pytest.approx(2 * _expected(20, upper=24))
    assert not enriched.evaluate([_layout(18)], track_visits=True)["complete"]


def test_extrapolate_supported_lengths_without_hiding_boundary_probes(tmp_path):
    p = _program(tmp_path)
    step = _layout(20)
    forecast = p.evaluate([step, step], allow_approximation=True)
    assert forecast["complete"] and not forecast["requests"]
    assert len(forecast["recommendations"]) == 2
    assert forecast["steps"][0]["coverage"]["methods"]["extrapolated"] == 2
    assert forecast["steps"][0]["total_s"] == pytest.approx(p.predict(_layout(16))["total_s"] + 0.004)
    assert not p.predict(step)["complete"], "The approximation must not leak into the strict cache."
    assert p.predict(_layout(12)) == p.predict(_layout(12), allow_approximation=True)
    assert not p.evaluate([step], track_visits=True, allow_approximation=True)["complete"]
    evidence = _clean(tmp_path / "supplement", [(13, 24, 0)])
    q = add_boundaries(p, forecast["recommendations"], evidence)
    assert q.predict(step)["complete"]
    assert not q.evaluate([step], allow_approximation=True)["recommendations"]
    p.save(tmp_path / "model.json.gz")
    adapter = ProgramTrainingCost.from_artifact(tmp_path / "model.json.gz", allow_approximation=True)
    estimate = adapter.for_simulation().estimate(TrainingWorkload((20,), 1), TrainingParallelism())
    assert estimate.latency_s == pytest.approx(forecast["total_s"] / 2)
    assert estimate.diagnostics["coverage"]["approximations"][0]["anchor"] == 16
    assert "forward" in estimate.diagnostics["extrapolation_notes"][0]


def test_length_approximation_requires_priced_anchors_and_known_schedule(tmp_path):
    p = _program(tmp_path)
    for layout in (_layout(40), _layout(2), _layout(10, width=2), _layout(8, count=2)):
        result = p.predict(layout, allow_approximation=True)
        assert not result["complete"] and not result["total_s"]
    data = copy.deepcopy(p.data)
    data["prices"]["forward"]["samples"][0]["seconds"][1] = None
    assert not TrainingProgram(data).predict(_layout(20), allow_approximation=True)["complete"]
    assert not TrainingProgram(data).predict(_layout(8), allow_approximation=True)["complete"]


def test_equal_physical_rows_do_not_mix_segment_counts(tmp_path):
    p = _program(tmp_path)
    block = ScheduleEntry("forward", "forward", 0)
    spec = copy.deepcopy(p.data["prices"][block.unit])
    for sample in list(spec["samples"]):
        n = sample["geometry"][0][0]
        geometry = [(n, 2, n // 2, n**2 // 2)]
        spec["samples"].append(dict(sample, geometry=geometry, seconds=[5 * t for t in sample["seconds"]]))
    surface = PriceSurface(p.identity, block, p.units[block.unit], spec, 2)
    single = surface.quote([(16, 1, 16, 256)], micro=0)[0]
    packed = surface.quote([(16, 2, 8, 128)], micro=0)[0]
    assert np.allclose(5 * single, packed)
    assert np.allclose(surface.extrapolate([(20, 2, 10, 200)], micro=0)[0], packed * 1.25)
    assert surface.extrapolate([(24, 3, 8, 192)], micro=0) is None


def test_probe_fills_only_the_requested_pack_even_at_equal_rows(tmp_path):
    p = _program(tmp_path)
    data = copy.deepcopy(p.data)
    key = "forward"
    samples = data["prices"][key]["samples"]
    sample = samples[0]
    n = sample["geometry"][0][0]
    price = sample["seconds"][2]
    other = dict(sample, geometry=[(n, 2, n // 2, n**2 // 2)], seconds=list(sample["seconds"]))
    # Also put an incomplete observation beyond the joint trial count.
    samples.extend(dict(copy.deepcopy(sample), step=p.trials + i) for i in range(p.trials))
    samples[-1]["seconds"][2] = other["seconds"][2] = None
    samples.append(other)
    q = TrainingProgram(data)
    gaps = q.evaluate([_layout(n)])["requests"]
    assert len(gaps) == 1 and gaps[0]["segments"] == [1]
    manifest = probe_manifest(q, gaps)
    probe = manifest["probes"][0]["id"]
    repaired = fill_probes(q, gaps, dict(manifest=manifest, samples={probe: [[price]]}))
    assert repaired.predict(_layout(n))["complete"]
    assert repaired.surfaces[key].quote(other["geometry"], micro=0)[2] == "missing"


def test_cli_refuses_partial_total_and_overwrite(tmp_path):
    _program(tmp_path)
    artifact = tmp_path / "p.json.gz"
    main(["fit", str(tmp_path / "native"), str(tmp_path / "clean"), "-o", str(artifact)])
    work = tmp_path / "layouts.json"
    _write(work, [_layout(10), _layout(40)])
    report = tmp_path / "report.json"
    command = ["estimate", str(artifact), str(work), "-o", str(report)]
    assert main(command) == 3
    assert read(report)["total_s"] is None
    with pytest.raises(SystemExit):
        main(command)
    file = read(artifact)
    file["program"]["samples"].append("altered")
    _write(artifact, file)
    with pytest.raises(ValueError, match="integrity"):
        TrainingProgram.load(artifact)


def _collective(asc=False):
    return dict(op="all_reduce", members=[0, 1], asynchronous=asc, src=None, dtype="torch.float16", reduce_op="SUM")


def test_joint_pricing_keeps_a_slow_rank_across_interpolation():
    b = ScheduleEntry("forward", "forward", 0)
    lines = [
        [dict(layer=-1, op="arrive"), dict(layer=-1, op="sync", collective=_collective()), dict(layer=-1, op="tail")]
        for _ in range(2)
    ]
    graph = lower_unit(b.phase, lines, [{}, {}])
    assert graph.slots[-1].arrivals == ((0, "r0/0/-1/arrive"), (1, "r1/0/-1/arrive"))
    samples = [
        dict(step=0, micro=0, geometry=[[x, 1, x, x * x]] * 2, seconds=times)
        for x, times in [(8, [10, 1, 1, 1, 2]), (16, [1, 1, 10, 1, 2])]
    ]
    spec = dict(names=[n.name for n in graph.graph.nodes], samples=samples)
    book = PriceSurface("id", b, graph, spec, 1)
    target = [[12, 1, 12, 144]] * 2
    panels = book.quote(target, micro=0)
    factors, weights = joint_scenarios([panels[0]])
    times = Timeline((b,), {b.unit: graph})
    result = times.run(factors, weights=weights, explain=True)
    assert result["total_s"] == pytest.approx(13)
    assert result["critical_s"]["family"]["all_reduce"] == pytest.approx(2)
    old = np.mean([s["seconds"] for s in samples], axis=0, keepdims=True)
    assert times.run(old)["total_s"] == pytest.approx(8.5)
    assert not book.covers([[17, 1, 17, 289], [7, 1, 7, 49]], micro=0)
    broken = copy.deepcopy(spec)
    broken["samples"][0]["seconds"][-1] = None
    gaps = PriceSurface("id", b, graph, broken, 1).quote(target, micro=0)[1]
    assert len(gaps) == 1 and gaps[0]["kind"] == "collective"


def test_async_submission_can_overlap_until_explicit_wait():
    b = ScheduleEntry("backward", "backward", 0)
    lines = [
        [
            dict(layer=-1, op="host", collective=_collective(True), us=a),
            dict(layer=-1, op="work", us=s),
            dict(layer=-1, op="end", wait=[0, 0], us=1),
        ]
        for a, s in [(10, 2), (1, 10)]
    ]
    g = lower_unit(b.phase, lines, [{}, {}])
    values = g.prices(lines, [])[None, :]
    result = Timeline((b,), {b.unit: g}).run(values, explain=True)
    assert result["total_s"] == pytest.approx(13e-6)
    assert result["critical_s"]["family"]["issued_all_reduce"] == 0
    assert result["families"]["wait_all_reduce"] == 2
    lines[0].pop()
    with pytest.raises(ValueError, match="no completion"):
        lower_unit(b.phase, lines, [{}, {}])


def test_symmetric_expert_splits_are_bound_by_layer_and_direction():
    ranks = [dict(mesh=dict(ep=[0, 1]), layers=[dict(experts=[r]) for _ in range(2)]) for r in range(2)]
    batch = [dict(routes=[{"0": [3, 3], "1": [3, 3]}]) for _ in range(2)]
    call = dict(_collective(), op="all_to_all_single", send=[3, 3], recv=[3, 3], shape=[6, 32])
    lines = [
        [
            item
            for i in (0, 1)
            for item in (
                dict(op="mlp", layer=i, collective=call.copy()),
                dict(op="experts", layer=i),
                dict(op="mlp", layer=i, collective=call.copy()),
            )
        ]
        for _ in range(2)
    ]
    _assign_exchanges(lines, validate_collectives(lines), batch, ranks, 0)
    assert [(x["collective"]["layer"], x["collective"]["flow"]) for x in lines[1] if "collective" in x] == [
        (0, "dispatch"),
        (0, "return"),
        (1, "dispatch"),
        (1, "return"),
    ]
    lines[1][-1]["collective"]["recv"] = [1, 5]
    with pytest.raises(ValueError, match="transposes"):
        validate_collectives(lines)


def test_distinct_mesh_strategy_and_compatible_calibration(tmp_path):
    p = _program(tmp_path)
    p.save(tmp_path / "p.json.gz")
    mesh = TrainingParallelism()
    adapter = ProgramTrainingCost.from_artifact(tmp_path / "p.json.gz", mesh)
    estimate = adapter.estimate(TrainingWorkload((12,), 1), mesh)
    assert estimate.latency_s == pytest.approx(_expected(12))
    assert estimate.diagnostics["coverage"]["step_boundaries_checked"]
    with pytest.raises(ValueError, match="meshes differ"):
        ProgramTrainingCost.from_artifact(tmp_path / "p.json.gz", TrainingParallelism(ep=2))
    _write(
        tmp_path / "clean" / "program-environment-0.json",
        dict(p.ranks[0], deployment=dict(p.config, recompute="full")),
    )
    with pytest.raises(ValueError, match="deployment"):
        compile_program(tmp_path / "native", tmp_path / "clean")


def test_lookahead_does_not_consume_startup_prices(tmp_path):
    p = _program(tmp_path)
    visits = _clean(tmp_path / "visits", [(20, 12, 2), (21, 12, 0), (22, 12, 0)])
    program = first_visits(p, visits)
    program.save(tmp_path / "run.json.gz")
    fresh = ProgramTrainingCost.from_artifact(tmp_path / "run.json.gz", track_visits=True)
    a, b = fresh.for_simulation(), fresh.for_simulation()
    w, mesh = TrainingWorkload((12,), 1), TrainingParallelism()
    proposal = a.estimate(w, mesh)
    assert a.estimate(w, mesh).latency_s == proposal.latency_s
    a.commit_step(proposal)
    assert a.estimate(w, mesh).latency_s == pytest.approx(proposal.latency_s - 0.004)
    assert b.estimate(w, mesh).latency_s == proposal.latency_s
    assert fresh.estimate(w, mesh).latency_s == proposal.latency_s


def test_price_cache_respects_shape_history_and_cannot_hide_uncovered_work(tmp_path):
    p = _program(tmp_path)
    first = p.predict(_layout(8))
    copied = first["total_s"]
    first["coverage"]["trial_rows"] = 999
    first["total_s"] = 0
    other = p.predict(_layout(8, ident=205))
    assert other["total_s"] == copied
    assert other["coverage"]["trial_rows"] != 999
    assert len(p.cache) == 1
    assert p.predict(_layout(24))["total_s"] is None
    assert p.predict(_layout(8, count=3))["total_s"] is None
    assert p.predict(_layout(16))["total_s"] > copied
    assert len(p.cache) == 2
    with pytest.raises(ValueError):
        rows = _layout(8)
        rows[0]["microbatches"][0]["lengths"] = [12]
        p.predict(rows)
