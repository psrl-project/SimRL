"""Declare schedule entries, interval ownership and the physical communication inventory."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from ...checkpoint import CheckpointPolicy
from .layout import StepLayout


@dataclass(frozen=True)
class ScheduleEntry:
    """One invocation of a reusable unit at a specific microbatch index."""

    unit: str
    phase: str
    index: int = -1

    @property
    def variable(self) -> bool:
        return self.phase in ("forward", "backward")

    def geometry(self, layout: StepLayout) -> list[tuple[int, int, int, int]]:
        if not self.variable:
            return []
        return [
            (
                m["token_rows"],
                len(m["lengths"]),
                max(m["attention_lengths"]),
                sum(s * s for s in m["attention_lengths"]),
            )
            for m in layout.column(self.index)
        ]


@lru_cache(maxsize=64)
def schedule(count: int) -> tuple[ScheduleEntry, ...]:
    """Bind the final sync window once, independently of the local order of each stage."""
    if type(count) is not int or count < 1:
        raise ValueError("A schedule requires a positive microbatch count.")
    result = [ScheduleEntry("begin", "sync")]
    for index in range(count):
        result.append(ScheduleEntry("forward", "forward", index))
        result.append(ScheduleEntry("after_forward", "sync", index))
        result.append(ScheduleEntry("backward", "backward", index))
        # The captured final window includes its sync envelope. Never charge both.
        boundary = "finalize_gradients" if index == count - 1 else "after_backward"
        result.append(ScheduleEntry(boundary, "sync", index))
    result.extend([ScheduleEntry("update", "optimizer"), ScheduleEntry("finish", "sync")])
    return tuple(result)


def validate_order(windows: list[dict], count: int) -> None:
    """Check native and timing windows against the same schedule used for prediction."""
    # Synchronization windows carry no microbatch ID in the captured records.
    expected = [(block.phase, block.index if block.variable else -1) for block in schedule(count)]
    if [(window["phase"], window["micro"]) for window in windows] != expected:
        raise ValueError("Missing, repeated or reordered microbatch, update or step boundary.")


def validate_sample(sample: list[dict], world: int, count: int, *, pipeline=False) -> None:
    """Check rank alignment, phase prices and ownership of post-update collectives."""
    if len(sample) != world:
        raise ValueError("Missing aligned physical rank in the window prices.")
    for r, item in enumerate(sample):
        windows = item["windows"]
        validate_order(windows, count)
        for i, window in enumerate(windows):
            x = window["local_ms"]
            if not math.isfinite(x) or x < 0 or (window["phase"] != "sync" and x == 0):
                raise ValueError("Invalid native phase price.")
            if (
                window["pieces"]
                and i != len(windows) - 1
                and not (pipeline and window["phase"] in ("sync", "optimizer"))
            ):
                raise ValueError("An inner collective would be double-counted in the outer graph.")
        for call in (c for w in windows for c in w["pieces"]):
            members = call["members"]
            if (
                not call.get("op")
                or r not in members
                or len(set(members)) != len(members)
                or not set(members) <= set(range(world))
                or any(not math.isfinite(call[k]) or call[k] < 0 for k in ("local_ms", "collective_ms"))
            ):
                raise ValueError("Invalid post-update collective or price.")


def _validate_stages(ranks: list[dict], pp: int, depth: int) -> None:
    """Check stage ownership, including unequal partitions and noncontiguous process groups."""
    ownership = {}
    devices = set()
    for r, row in enumerate(ranks):
        mesh = row["mesh"]
        group = mesh.get("pp", [])
        stage = mesh.get("stage")
        device = mesh.get("pipeline_device") or {}
        placement = (device.get("host"), device.get("gpu"))
        if not placement[0] or placement[1] in (None, "") or placement in devices:
            raise ValueError("Every physical pipeline rank requires a distinct host and GPU binding.")
        devices.add(placement)
        if (
            type(stage) is not int
            or not 0 <= stage < pp
            or len(group) != pp
            or len(set(group)) != pp
            or group[stage] != r
            or mesh.get("pre_process") is not (stage == 0)
            or mesh.get("post_process") is not (stage == pp - 1)
            or type(mesh.get("tied")) is not bool
            or type(mesh.get("sequence_parallel")) is not bool
        ):
            raise ValueError(f"Invalid pipeline group or stage boundaries for rank {r}.")
        lane = mesh["tp"].index(r)
        for i, peer in enumerate(group):
            if type(peer) is not int or peer not in range(len(ranks)):
                raise ValueError("Pipeline partner outside the training mesh.")
            other = ranks[peer]["mesh"]
            if (
                other.get("stage") != i
                or other.get("pp") != group
                or other["tp"].index(peer) != lane
                or any(other.get(k) != mesh[k] for k in ("replica", "tied", "sequence_parallel"))
            ):
                raise ValueError("Inconsistent pipeline partners, replicas or tensor lanes.")
        for axis in ("tp", "dp", "ep"):
            if any(p not in range(len(ranks)) or ranks[p]["mesh"].get("stage") != stage for p in mesh[axis]):
                raise ValueError(f"{axis} communication crosses a pipeline boundary.")
        if any(ranks[p]["mesh"]["tp"].index(p) != lane for p in mesh["dp"]):
            raise ValueError("Inconsistent tensor lanes across data parallel replicas.")
        layers = tuple((t.get("global_index"), t["attention"], t["mlp"]) for t in row["layers"])
        if not layers or ownership.setdefault(stage, layers) != layers:
            raise ValueError("Pipeline peers disagree on the local transformer stack.")
    if [layer[0] for i in range(pp) for layer in ownership[i]] != list(range(depth)):
        raise ValueError("Pipeline stages must cover the global transformer stack exactly once in model order.")


def validate_inventory(ranks: list[dict], config: dict) -> tuple[int, ...]:
    """Check independent model, process group, layer and expert inventories."""
    CheckpointPolicy(
        config.get("recompute", "none"),
        config.get("recompute_method"),
        config.get("recompute_num_layers"),
        tuple(config.get("recompute_modules", ())),
    )
    pp = config.get("pp", 1)
    if type(pp) is not int or pp < 1 or config.get("vpp", 1) not in (1, None) or config.get("cp", 1) != 1:
        raise ValueError("Training programs require a noninterleaved pipeline and CP=1.")
    size = config["tp"] * config["dp"] * pp
    if not ranks or len(ranks) != size:
        raise ValueError("Incomplete rank inventory.")
    reference = ranks[0]
    depth = reference["model"]["num_hidden_layers"]
    if pp > 1:
        _validate_stages(ranks, pp, depth)
    for r, rank in enumerate(ranks):
        if (
            rank["rank"] != r
            or rank["deployment"] != config
            or any(rank[k] != reference[k] for k in ("model", "device", "torch_version", "cuda"))
            or (pp == 1 and len(rank["layers"]) != depth)
            or not depth
            or bool(rank["placement"]) != bool(config.get("optimizer_cpu_offload"))
        ):
            raise ValueError(f"Missing or incompatible training inventory on rank {r}.")
        for axis in ("tp", "dp", "ep"):
            group = rank["mesh"][axis]
            if (
                len(group) != config[axis]
                or len(set(group)) != len(group)
                or r not in group
                or any(p not in range(size) or ranks[p]["mesh"][axis] != group for p in group)
            ):
                raise ValueError(f"Inconsistent {axis} partners for rank {r}.")
        for i, layer in enumerate(rank["layers"]):
            if layer["index"] != i or not layer["attention"] or not layer["mlp"]:
                raise ValueError("Missing physical layer implementation.")
            if "experts" in layer:
                owners = [e for p in rank["mesh"]["ep"] for e in ranks[p]["layers"][i]["experts"]]
                if sorted(owners) != list(range(layer["total_experts"])):
                    raise ValueError(f"Expert partition is incomplete at layer {i}.")
    replicas = tuple(row["mesh"]["replica"] for row in ranks)
    for r, row in enumerate(ranks):
        stage = row["mesh"].get("stage", 0)
        peers = {p for p, peer in enumerate(ranks) if peer["mesh"].get("stage", 0) == stage}
        if {p for p in peers if replicas[p] == replicas[r]} != set(row["mesh"]["tp"]) or {
            replicas[p] for p in row["mesh"]["dp"]
        } != set(range(config["dp"])):
            raise ValueError("Replica ownership differs from the tensor and data parallel groups.")
    return replicas


def validate_record(row: dict, rank: dict, layout: StepLayout) -> None:
    """Check measured events against the inventory independently of their prices."""
    validate_order(row["windows"], layout.count)
    layers = rank["layers"]
    config = rank["deployment"]
    if len(row["routes"]) != layout.count:
        raise ValueError("Incomplete microbatch routing inventory.")
    for i, routes in enumerate(row["routes"]):
        routed = {str(t["index"]) for t in layers if "experts" in t}
        if set(routes) != routed:
            raise ValueError("Missing or extra native router invocation.")
        for key, counts in routes.items():
            layer = layers[int(key)]
            if len(counts) != layer["total_experts"] or any(type(x) is not int or x < 0 for x in counts):
                raise ValueError("Invalid tokens per expert.")
            rows = layout.column(i)[rank["rank"]]["token_rows"]
            if sum(counts) * config["tp"] != rows * layer["top_k"]:
                raise ValueError("Expert routing does not conserve the token assignments.")
    for index, window in enumerate(row["windows"]):
        chunks = window["chunks"]
        if index != len(row["windows"]) - 3 and any(tag["op"] == "finalize_gradients" for tag in chunks):
            raise ValueError("Gradient finalization must occur only after the final backward pass.")
        phase = window["phase"]
        if not chunks:
            raise ValueError("A schedule interval has no owner.")
        if phase not in ("forward", "backward"):
            continue
        tags = {(v["op"], v["layer"]) for v in chunks if "collective" not in v}
        suffix = "" if phase == "forward" else "_grad"
        first = rank["mesh"].get("pre_process", True)
        last = rank["mesh"].get("post_process", True)
        outer = ["embedding"] if first else []
        if last:
            outer.extend(("final_norm", "projection", "loss"))
            if phase == "forward":
                outer.append("reduce_loss")
        for name in ("embedding", "final_norm", "projection", "loss"):
            if name not in outer and (name + suffix, -1) in tags:
                raise ValueError(f"Unexpected {name} on a pipeline stage without that module.")
        required = {(s + suffix, -1) for s in outer}
        for layer in layers:
            i = layer["index"]
            required.update((s + suffix, i) for s in ("attention", "mlp"))
            if "experts" in layer:
                required.add(("experts" + suffix, i))
        if not required <= tags:
            raise ValueError(f"Missing {phase} module boundaries {sorted(required - tags)[:6]!r}.")
        replay = {(v["op"], v["layer"]) for v in chunks if v.get("replay")}
        if phase == "backward":
            mode = config.get("recompute", "none")
            if mode == "none" and replay:
                raise ValueError("Unplanned activation replay.")
            if mode == "full":
                n = config["recompute_num_layers"] if config["recompute_method"] == "block" else len(layers)
                for family in ("attention", "mlp", "experts"):
                    plan = {i for i in range(n) if family != "experts" or "experts" in layers[i]}
                    if {i for name, i in replay if name == family} != plan:
                        raise ValueError(f"Incomplete full activation replay of {family}.")
            if mode == "selective":
                expected = {
                    v["layer"] for v in row["windows"][4 * window["micro"] + 1]["chunks"] if v["op"] == "core_attn"
                }
                if not expected or expected != {i for name, i in replay if name == "core_attn"}:
                    raise ValueError("Incomplete selective attention replay.")
    mesh = rank["mesh"]
    if config.get("pp", 1) > 1 and mesh["tied"] and (mesh["pre_process"] or mesh["post_process"]):
        endpoints = {mesh["pp"][0], mesh["pp"][-1]}
        if not any(
            tag["op"] == "finalize_gradients"
            and call.get("op") == "all_reduce"
            and set(call["members"]) == endpoints
            and not call["asynchronous"]
            for tag in row["windows"][-3]["chunks"]
            for call in (tag.get("collective", {}),)
        ):
            raise ValueError("Tied pipeline embeddings require a gradient reduction between the outer stages.")
    labels = {v["op"] for w in row["windows"] for v in w["chunks"]}
    if not {"zero_optimizer", "zero_buffer", "finalize_gradients", "optimizer_update"} <= labels:
        raise ValueError("Missing zeroing, gradient finalization or optimizer update.")


def validate_collectives(lines: list[list[dict]], *, symbolic: bool = False) -> dict:
    """Join by the occurrence within one process group, checking splits in both directions."""
    calls = {}
    for r, line in enumerate(lines):
        seen = Counter()
        for i, op in enumerate(line):
            if "collective" not in op:
                continue
            call = op["collective"]
            members = tuple(call["members"])
            if r not in members or len(members) < 2 or len(set(members)) != len(members):
                raise ValueError("A communication group has invalid membership.")
            key = (members, seen[members])
            seen[members] += 1
            calls.setdefault(key, {})[r] = (i, call)
    for (group, _), peers in calls.items():
        if peers.keys() != set(group):
            raise ValueError("A collective has a missing participant.")
        tags = [peers[r][1] for r in group]
        if any(any(x[k] != tags[0][k] for k in ("op", "dtype", "asynchronous", "src", "reduce_op")) for x in tags):
            raise ValueError("Inconsistent collective operation or data type.")
        if symbolic:
            if tags[0]["op"] == "all_to_all_single" and (
                len({(t.get("flow"), t.get("layer")) for t in tags}) != 1
                or tags[0].get("flow") not in ("dispatch", "return")
                or tags[0].get("layer", -1) < 0
            ):
                raise ValueError("Ranks disagree on the expert payload.")
            continue
        for i, call in enumerate(tags):
            if call["op"] == "all_to_all_single":
                if (
                    len(call["send"]) != len(group)
                    or len(call["recv"]) != len(group)
                    or any(type(v) is not int or v < 0 for v in call["send"] + call["recv"])
                    or call["send"] != [peer["recv"][i] for peer in tags]
                ):
                    raise ValueError("All-to-All split vectors are not transposes.")
            elif call["shape"] != tags[0]["shape"]:
                raise ValueError("The collective tensor shapes disagree across ranks.")
    return calls
