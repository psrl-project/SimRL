"""Define schedule roles, interval ownership and the physical communication inventory."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from ...checkpoint import CheckpointPolicy
from .layout import StepLayout, role


@dataclass(frozen=True)
class Block:
    """One phase or synchronization interval in a single stage Megatron schedule."""

    key: str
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


def schedule(count: int) -> tuple[Block, ...]:
    """Generate the actual alternating schedule, with one update after the final gradient."""
    result = [Block("begin", "sync")]
    for index in range(count):
        position = role(index, count)
        for phase in ("forward", "backward"):
            result.append(Block(f"{position}/{phase}", phase, index))
            result.append(Block(f"{position}/after_{phase}", "sync", index))
    result.extend([Block("update", "optimizer"), Block("finish", "sync")])
    return tuple(result)


def validate_order(windows: list[dict], count: int) -> None:
    """Check native and timing windows against the same schedule used for prediction."""
    # Synchronization windows carry no microbatch ID in the captured records.
    expected = [(block.phase, block.index if block.variable else -1) for block in schedule(count)]
    if [(window["phase"], window["micro"]) for window in windows] != expected:
        raise ValueError("Missing, repeated or reordered microbatch, update or step boundary.")


def validate_sample(sample: list[dict], world: int, count: int) -> None:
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
            if window["pieces"] and i != len(windows) - 1:
                raise ValueError("An inner collective would be double-counted in the outer graph.")
        for call in windows[-1]["pieces"]:
            members = call["members"]
            if (
                not call.get("op")
                or r not in members
                or len(set(members)) != len(members)
                or not set(members) <= set(range(world))
                or any(not math.isfinite(call[k]) or call[k] < 0 for k in ("local_ms", "collective_ms"))
            ):
                raise ValueError("Invalid post-update collective or price.")


def validate_inventory(ranks: list[dict], config: dict) -> tuple[int, ...]:
    """Check independent model, process group, layer and expert inventories."""
    CheckpointPolicy(
        config.get("recompute", "none"),
        config.get("recompute_method"),
        config.get("recompute_num_layers"),
        tuple(config.get("recompute_modules", ())),
    )
    size = config["tp"] * config["dp"]
    if config.get("pp", 1) != 1 or config.get("cp", 1) != 1:
        raise ValueError("Only single-stage TP/DP/EP programs are supported.")
    if not ranks or len(ranks) != size:
        raise ValueError("Incomplete rank inventory.")
    reference = ranks[0]
    depth = reference["model"]["num_hidden_layers"]
    for r, rank in enumerate(ranks):
        if (
            rank["rank"] != r
            or rank["deployment"] != config
            or any(rank[k] != reference[k] for k in ("model", "device", "torch_version", "cuda"))
            or len(rank["layers"]) != depth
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
        if {p for p in range(size) if replicas[p] == replicas[r]} != set(row["mesh"]["tp"]) or {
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
    for window in row["windows"]:
        chunks = window["chunks"]
        phase = window["phase"]
        if not chunks:
            raise ValueError("A schedule interval has no owner.")
        if phase not in ("forward", "backward"):
            continue
        tags = {(v["op"], v["layer"]) for v in chunks if "collective" not in v}
        suffix = "" if phase == "forward" else "_grad"
        outer = ["embedding", "final_norm", "projection", "loss"]
        if phase == "forward":
            outer.append("reduce_loss")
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
