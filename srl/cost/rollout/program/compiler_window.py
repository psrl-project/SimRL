"""Resolve compiler partitions, CUDA stream events and device launches inside one timed step."""

from __future__ import annotations

import gzip
import json
import re
import subprocess
from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache


def read_trace(path):
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt") as stream:
        return json.load(stream)["traceEvents"]


@lru_cache(maxsize=8192)
def demangle(name):
    if name.startswith("_Z"):
        name = subprocess.run(["c++filt", "-n", name], check=True, capture_output=True, text=True).stdout.strip()
    return re.sub(r"\s+", "", name)


def device_signature(category, name, args):
    if category == "kernel":
        return category, demangle(name), tuple(args["grid"]), tuple(args["block"])
    return (category, name, args.get("bytes", 0))


def driver_copy(event):
    """Recognize observed driver implementations of a captured device copy, keeping the priced signature."""
    return event["cat"] == "kernel" and event["name"] in {"memcpy32_post", "memcpy128"}


def match_native(rows, native):
    """Locate a captured compiler partition by its actual native launches, including geometry."""
    actual = [
        ("gpu_memcpy",)
        if driver_copy(e)
        else device_signature(e["cat"], e["name"], e["args"])
        if e["cat"] == "kernel"
        else (e["cat"],)
        for e in rows
    ]
    solutions = set()
    for sequence in native.values():
        cursor = 0
        owners = []
        for region, launches in sequence:
            expected = Counter()
            for launch in launches:
                if launch[0] == "kernel":
                    kind, name, grid, block = launch
                    expected[kind, demangle(name), tuple(grid), tuple(block)] += 1
                else:
                    expected[(launch[0],)] += 1
            count = sum(expected.values())
            if Counter(actual[cursor : cursor + count]) != expected:
                break
            owners.extend([region] * count)
            cursor += count
        else:
            tail = actual[cursor:]
            tail_events = rows[cursor:]
            if len(tail_events) <= 1 and all(
                (e["cat"] == "gpu_memcpy" and "DtoD" in e["name"]) or driver_copy(e) for e in tail_events
            ):
                solutions.add(
                    (tuple(owners + ["runner/graph_output_copy"] * len(tail)), tuple(name for name, _ in sequence))
                )
    if len(solutions) != 1:
        raise ValueError(f"CUDA graph replay has {len(solutions)} matching native partition manifests.")
    return next(iter(solutions))


def _comm(name):
    compact = name.lower().replace("_", "")
    if "vllm" in compact and re.search(r"crossdevicereduce[12]stage", compact):
        return "allreduce"
    for label in ("allgather", "reducescatter", "allreduce", "alltoall", "sendrecv", "broadcast"):
        if label in compact and any(
            x in compact
            for x in (
                "nccl",
                "mnnvl",
                "crossdevice",
                "customallreduce",
                "cross_device",
                "vllm",
                "lamport",
                "symm",
                "flashinfer",
            )
        ):
            return label
    if "nccl" in compact and "devkernelreduce" in compact:
        return "reduce"
    if "nccl" in compact and "kernel" in compact:
        raise ValueError(f"Unclassified NCCL device implementation {name!r}.")
    return None


class WindowReader:
    def __init__(self, events):
        self.api = [e for e in events if e.get("ph") == "X" and e.get("cat") in ("cuda_runtime", "cuda_driver")]
        self.device = [
            e for e in events if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memset", "gpu_memcpy")
        ]
        self.annotations = [e for e in events if e.get("ph") == "X" and e.get("cat") == "user_annotation"]
        self.expert_calls = [
            e for e in events if e.get("cat") == "cpu_op" and e["name"].split("::")[-1] == "moe_forward"
        ]
        self.cpu = {
            e["args"]["External id"]: e["name"]
            for e in events
            if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})
        }
        self.sync = {
            e["args"]["correlation"]: e["args"]
            for e in events
            if e.get("cat") == "cuda_sync" and e.get("name") == "Stream Wait Event"
        }

    def window(self, bid, native, expected=None):
        def marker(kind):
            found = [e for e in self.annotations if e["name"] == f"simrl/{kind}/{bid}"]
            if len(found) != 1:
                raise ValueError(f"Ambiguous {kind} marker in step {bid}.")
            return found[0]

        begin, end = marker("begin"), marker("end")
        thread = [e for e in self.api if (e["pid"], e["tid"]) == (begin["pid"], begin["tid"])]

        def recording(mark):
            records = [
                e["ts"]
                for e in thread
                if e["name"].startswith("cudaEventRecord") and mark["ts"] <= e["ts"] <= mark["ts"] + mark["dur"]
            ]
            if len(records) != 1:
                raise ValueError(f"Invalid timer event at {mark['name']}.")
            return records[0]

        left, right = recording(begin), recording(end)
        apis = {e["args"]["correlation"]: e for e in thread if left < e["ts"] < right}
        dev = sorted((e for e in self.device if e["args"]["correlation"] in apis), key=lambda e: e["ts"])
        if not dev or len({e["args"]["device"] for e in dev}) != 1:
            raise ValueError(f"Missing or ambiguous GPU for batch {bid}.")
        device = dev[0]["args"]["device"]
        t0 = dev[0]["ts"]
        t1 = max(e["ts"] + e["dur"] for e in dev)
        if any(
            e["args"]["device"] == device
            and e["args"]["correlation"] not in apis
            and e["ts"] < t1
            and e["ts"] + e["dur"] > t0
            for e in self.device
        ):
            raise ValueError("Unowned device activity intersects the measured window.")
        regions = sorted(
            (
                e
                for e in self.annotations
                if e["name"].startswith("simrl/fx/") and e["tid"] == begin["tid"] and left < e["ts"] < right
            ),
            key=lambda e: e["ts"],
        )
        starts = [e["ts"] for e in regions]
        expert_calls = [e for e in self.expert_calls if left <= e["ts"] < right and e["tid"] == begin["tid"]]
        collectives = [
            e
            for e in self.annotations
            if e["name"].startswith("simrl/group/") and e["tid"] == begin["tid"] and left < e["ts"] < right
        ]
        seen = [e["name"].removeprefix("simrl/") for e in regions]
        owners = {}
        native_parents = defaultdict(set)
        native_groups = {}
        replay_streams = {}
        native_marks = [
            e for e in self.annotations if e["name"].startswith("simrl/native/") and e["tid"] == begin["tid"]
        ]
        for cid, api in apis.items():
            if api["name"] in ("cudaGraphLaunch", "cuGraphLaunch"):
                group = [(i, e) for i, e in enumerate(dev) if e["args"]["correlation"] == cid]
                if not group:
                    continue
                region_index = bisect_left(starts, api["ts"]) - 1
                enclosing = None
                if region_index >= 0 and api["ts"] <= regions[region_index]["ts"] + regions[region_index]["dur"]:
                    enclosing = regions[region_index]["name"].removeprefix("simrl/")
                if native.get("format") == "native.dag.v1":
                    from .native_replay import bind_replay

                    marks = [e for e in native_marks if e["ts"] <= api["ts"] <= e["ts"] + e["dur"]]
                    if len(marks) != 1:
                        raise ValueError("Missing unique capture ID for native replay.")
                    _, _, sequence, stream = marks[0]["name"].split("/")
                    manifest = native["graphs"][sequence]
                    attribution, edges = bind_replay(manifest, group, enclosing, native_groups)
                    owners.update(attribution)
                    native_parents.update(edges)
                    replay_streams[cid] = int(stream)
                    if not enclosing:
                        seen.extend(manifest["regions"])
                else:
                    if len({e["args"]["stream"] for _, e in group}) > 1:
                        raise ValueError("Multi-stream replay requires a native capture dependency manifest.")
                    if enclosing:
                        attribution = [enclosing] * len(group)
                    else:
                        attribution, executed = match_native([e for _, e in group], native)
                        seen.extend(executed)
                    owners.update((i, region) for (i, _), region in zip(group, attribution, strict=True))

        if expected is not None and Counter(seen) != Counter(expected):
            raise ValueError("Observed compiler invocations differ from the FX stitching graph.")
        lanes = {}
        rows = []
        per_stream = defaultdict(list)
        correlations = {e["args"]["correlation"] for e in dev}
        launch_order = {cid: i for i, cid in enumerate(sorted(correlations, key=lambda c: (apis[c]["ts"], c)))}
        for i, e in enumerate(dev):
            a = e["args"]
            cid = a["correlation"]
            api = apis[cid]
            owner = owners.get(i)
            if owner is None:
                j = bisect_left(starts, api["ts"]) - 1
                if j >= 0 and api["ts"] <= regions[j]["ts"] + regions[j]["dur"]:
                    owner = regions[j]["name"].removeprefix("simrl/")
                else:
                    source = self.cpu.get(a.get("External id"))
                    if source not in {"aten::index", "aten::mm", "aten::copy_", "vllm::all_gather"}:
                        raise ValueError(f"Device launch outside a known runtime or FX origin: {e['name']}.")
                    owner = "runner/" + source
            lane = lanes.setdefault(a["stream"], len(lanes))
            comm = _comm(e["name"])
            scope = [e for e in collectives if e["ts"] <= api["ts"] <= e["ts"] + e["dur"]]
            group_call = (
                (min(scope, key=lambda e: e["dur"])["name"] if scope else native_groups.get(i)) if comm else None
            )
            rows.append(
                dict(
                    owner=owner,
                    launch=(launch_order[cid], api["name"]),
                    group_call=group_call,
                    expert=any(e["ts"] <= api["ts"] <= e["ts"] + e["dur"] for e in expert_calls),
                    signature=device_signature(e["cat"], e["name"], a),
                    lane=lane,
                    comm=comm,
                    parents=sorted(native_parents[i]),
                    start=e["ts"] - t0,
                    duration=e["dur"],
                )
            )
            per_stream[a["stream"]].append((api["ts"], i))
        # A replay is one operation on its submitting stream even when the driver
        # places branches on other physical streams. All sinks order the next issue.
        issues = defaultdict(list)
        grouped = defaultdict(list)
        for i, event in enumerate(dev):
            grouped[event["args"]["correlation"]].append(i)
        for cid, indices in grouped.items():
            stream = replay_streams.get(cid, dev[indices[0]]["args"]["stream"])
            members = set(indices)
            predecessors = {p for i in indices for p in native_parents[i]}
            if cid in replay_streams:
                roots = [i for i in indices if not native_parents[i]]
                sinks = sorted(members - predecessors)
            else:
                roots, sinks = [indices[0]], [indices[-1]]
            issues[stream].append((apis[cid]["ts"], roots, sinks))
        for sequence in issues.values():
            sequence.sort()
            for previous, current in zip(sequence, sequence[1:]):
                for dest in current[1]:
                    rows[dest]["parents"] = sorted(set(rows[dest]["parents"]).union(previous[2]))
        main_stream = replay_streams.get(dev[0]["args"]["correlation"], dev[0]["args"]["stream"])
        links = sum(len(v) for v in native_parents.values())
        unresolved = []
        terminal_sources = set()
        for cid, api in apis.items():
            if api["name"] not in ("cudaStreamWaitEvent", "cuStreamWaitEvent"):
                continue
            metadata = self.sync.get(cid)
            if not metadata:
                unresolved.append(api["ts"])
                continue
            src, dst = metadata["wait_on_stream"], metadata["stream"]
            record = apis.get(metadata["wait_on_cuda_event_record_corr_id"])
            if record is None:
                continue
            earlier = [ends for t, _, ends in issues[src] if t < record["ts"]]
            later = [roots for t, roots, _ in issues[dst] if t > api["ts"]]
            if earlier and later:
                for dest in later[0]:
                    rows[dest]["parents"] = sorted(set(rows[dest]["parents"]).union(earlier[-1]))
                links += 1
            elif earlier and dst == main_stream:
                terminal_sources.update(earlier[-1])
                links += 1

        # Kineto suppresses waits on idle streams. Accept a missing wait only
        # when every possible in-window edge is already ordered by known events.
        parents = [set(row["parents"]) for row in rows]
        for sequence in per_stream.values():
            for (_, src), (_, dst) in zip(sequence, sequence[1:]):
                parents[dst].add(src)

        def ordered(src, dst):
            pending = [dst]
            seen = set()
            while pending:
                i = pending.pop()
                if i == src:
                    return True
                if i not in seen:
                    seen.add(i)
                    pending.extend(parents[i])
            return False

        for ts in unresolved:
            for a, source in issues.items():
                earlier = [ends for t, _, ends in source if t < ts]
                for b, destination in issues.items():
                    later = [roots for t, roots, _ in destination if t > ts]
                    if a != b and earlier and later and any(not ordered(i, j) for i in earlier[-1] for j in later[0]):
                        raise ValueError("Unresolved stream wait could add a new dependency.")
        if terminal_sources:
            if issues[main_stream]:
                terminal_sources.update(issues[main_stream][-1][2])
            rows.append(
                dict(
                    owner="runner/window_end",
                    signature=("boundary", "cudaEventRecord", 0),
                    lane=lanes.setdefault(main_stream, len(lanes)),
                    comm=None,
                    parents=sorted(terminal_sources),
                    start=t1 - t0,
                    duration=0.0,
                )
            )
        return rows, links
