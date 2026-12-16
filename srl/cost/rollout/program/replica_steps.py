"""Joint rounds with separate request layouts and an explicit inactive-replica forward."""

RANK_STRIDE = 8


def world_size(domain):
    return domain["tp"] * domain.get("dp", 1)


def joint_step(rows, domain):
    world = world_size(domain)
    replicas = {}
    if len(rows) != world or sorted(r["rank"] for r in domain["ranks"]) != list(range(world)):
        raise ValueError("Incomplete global worker inventory.")
    for worker in domain["ranks"]:
        rank = worker["rank"]
        members = worker["members"]
        if len(members) != domain["tp"] or rank not in members:
            raise ValueError("Invalid TP group in joint rounds.")
        if worker["replica"] in replicas and replicas[worker["replica"]] != min(members):
            raise ValueError("DP and TP worker groups disagree.")
        reps = replicas.setdefault(worker["replica"], min(members))
        row = rows[rank]
        if any(row.get(k) != rows[reps].get(k) for k in ("layout", "dispatch", "dummy", "request_ids")):
            raise ValueError("TP participants disagree on a replica-local schedule.")
        if row["dummy"] != (not row["layout"]):
            raise ValueError("Idle forward and request layout disagree.")
    if set(replicas) != set(range(domain["dp"])) or all(r["dummy"] for r in rows):
        raise ValueError("Joint round needs a complete deployment and at least one active replica.")
    sample = rows[0].get("sample", False)
    if any(r.get("sample", False) != sample for r in rows):
        raise ValueError("Partial EP group at a sampled round.")
    if "dp_tokens" in rows[0]:
        sizes = rows[0]["dp_tokens"]
        if len(sizes) != domain["dp"] or any(r.get("dp_tokens") != sizes for r in rows):
            raise ValueError("Ranks disagree on the runtime DP token vector.")
        for dp, rank in replicas.items():
            if sizes[dp] != rows[rank]["dispatch"][1]:
                raise ValueError("Runtime DP token counts disagree with local dispatch.")
    return dict(ranks=rows, representatives=[replicas[i] for i in sorted(replicas)], sample=sample)


def with_logits(base, count):
    """One output per request is implicit in a compact step."""
    return base if count is None or count == base[3] else (*base, count)


def logit_rows(local):
    return local[3] if len(local) == 7 else local[7]


def joint_features(step, local_features):
    # Joint coordinates use a fixed stride even when only some replicas finish a prompt.
    ranks = [(*x[:7], logit_rows(x)) for x in map(local_features, step["ranks"])]
    unique = [ranks[r] for r in step["representatives"]]
    active = {x[1] for x in unique if x[1] != "idle"}
    modes = {x[0] for x in unique}
    prefix = (
        next(iter(modes)) if len(modes) == 1 else "MULTIPLE",
        next(iter(active)) if len(active) == 1 else "mixed",
        *(sum(x[i] for x in unique) for i in (2, 3, 4, 5)),
        max(x[6] for x in unique),
        sum(x[7] for x in unique),
    )
    return (*prefix, *(v for x in ranks for v in x))


def rank_features(x, rank):
    if len(x) <= RANK_STRIDE:
        return x
    start = RANK_STRIDE * (rank + 1)
    return x[start : start + RANK_STRIDE]


def rank_offsets(x):
    """Skip the global aggregate when iterating over a joint step."""
    return range(RANK_STRIDE, len(x), RANK_STRIDE)


def price_dispatch(local):
    """Index a rank's price samples by padded size, active width and phase."""
    return local[2], local[3], local[1]


def dispatch_key(x):
    result = "/".join(map(str, x[:4]))
    if starts := rank_offsets(x):
        result += "@" + "+".join(",".join(map(str, x[i : i + 4])) for i in starts)
    return result


def withhold_partial_total(row):
    """Keep priced rounds available for diagnostics without publishing a partial prediction."""
    if "predicted_gpu_ms" in row and row["covered"] != row["steps"]:
        row["covered_gpu_ms"] = row["predicted_gpu_ms"]
        row["predicted_gpu_ms"] = None


def report_rounds(steps, predictions, domain, local_features, references=None):
    """Aggregate concurrent intervals once for the group and once per local request batch."""
    joint = {}
    replicas = {}
    workers = {row["rank"]: row for row in domain["ranks"]}

    def add(table, phase, bid, ranks):
        row = table.setdefault(phase, dict(steps=0, covered=0, predicted_gpu_ms=0.0))
        row["steps"] += 1
        if bid in predictions:
            row["covered"] += 1
            row["predicted_gpu_ms"] += max(predictions[bid][r] for r in ranks)
        if references is not None:
            row["measured_gpu_ms"] = row.get("measured_gpu_ms", 0.0) + max(references[r][bid] for r in ranks)

    for bid, step in steps.items():
        all_ranks = range(len(step["ranks"]))
        for phase in (local_features(step)[1], "total"):
            add(joint, phase, bid, all_ranks)
        for representative in step["representatives"]:
            worker = workers[representative]
            local = step["ranks"][representative]
            table = replicas.setdefault(str(worker["replica"]), {})
            if local["dummy"]:
                add(table, "idle", bid, worker["members"])
            else:
                for phase in (local_features(local)[1], "active_total"):
                    add(table, phase, bid, worker["members"])
    for table in [joint, *replicas.values()]:
        for row in table.values():
            withhold_partial_total(row)
            if references is not None and row["steps"] == row["covered"]:
                row["relative_error_pct"] = 100 * (row["predicted_gpu_ms"] / row["measured_gpu_ms"] - 1)
    return dict(joint=joint, replicas=replicas)
