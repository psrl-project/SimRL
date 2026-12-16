"""Read the scheduled workload, per-rank layouts and independent timing windows."""

import math

from srl.cost.graph.evidence import read

from .layout import RankLayout, StepLayout
from .replica_steps import dispatch_key, joint_step, world_size


def features(step):
    if "ranks" in step:
        return StepLayout.from_step(step).features
    return RankLayout.from_step(step).features()


def bucket(x):
    return dispatch_key(x)


def inventory(root):
    data = read(root / "workload.json")
    if data["schema"] != "workload.capture.v1" or not data["calls"]:
        raise ValueError("Incomplete real workload capture.")
    return data


def trajectory(folder, domain):
    size = world_size(domain) if isinstance(domain, dict) else domain
    ranks = [read(folder / f"steps-rank{r}.json") for r in range(size)]
    if isinstance(domain, dict) and domain.get("dp", 1) > 1:
        sequence = [str(n) for n in range(len(ranks[0]))]
        if not sequence or any(set(v) != set(sequence) for v in ranks):
            raise ValueError("Missing global EP participant or forward round.")
        return {bid: joint_step([v[bid] for v in ranks], domain) for bid in sequence}
    if not ranks[0] or any(v != ranks[0] for v in ranks[1:]):
        raise ValueError("TP participants disagree on scheduler steps or dispatch.")
    return ranks[0]


def input_ids(data):
    return {r["prompt_digest"] for c in data["calls"] for r in c["requests"]}


def wall_time_ms(record):
    value = record.get("elapsed_ms")
    if type(value) not in (int, float) or not 0 < value < math.inf:
        raise ValueError("Expected a positive finite elapsed_ms.")
    return value


def rank_times(folder, steps, tp):
    ranks = [read(folder / f"times-rank{r}.json") for r in range(tp)]
    if any(set(t) != set(steps) or any(v <= 0 or not math.isfinite(v) for v in t.values()) for t in ranks):
        raise ValueError("Incomplete rank-local reference times.")
    return ranks


def measured(folder, steps, tp):
    ranks = rank_times(folder, steps, tp)
    return {b: max(t[b] for t in ranks) for b in steps}
