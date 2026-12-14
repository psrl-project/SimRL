"""Join independent routing observations with physical calibration steps."""

from collections import defaultdict
from pathlib import Path
from statistics import median

from srl.cost.graph.evidence import digest, read

from .partitions import verify_routing
from .replica_steps import world_size


def expert_work(routes, layer, rank, replicas):
    owners = routes[rank][layer]["local"]
    values = [routes[r][layer]["counts"] for r in replicas]
    return tuple(sum(v[e] for v in values) for e in owners)


def route_distance(a, b):
    return (
        abs(sum(a) - sum(b)),
        sum(abs(x - y) for x, y in zip(sorted(a), sorted(b), strict=True)),
        sum(abs(x - y) for x, y in zip(a, b, strict=True)),
    )


def validate(routes, domain):
    ranks = domain["ranks"]
    paths = {r["rank"]: Path("tp-" + "-".join(map(str, sorted(r["members"])))) for r in ranks}
    if not routes or set(routes) != {str(r) for r in paths}:
        raise ValueError("Incomplete expert routing observation.")
    for layers in routes.values():
        for row in layers.values():
            local = row["local"]
            if (
                row["tokens"] <= 0
                or not 0 < row["top_k"] <= len(row["counts"])
                or len(set(local)) != len(local)
                or any(type(e) is not int or not 0 <= e < len(row["counts"]) for e in local)
            ):
                raise ValueError("Invalid expert placement or token count.")
    return verify_routing(routes, paths, partitioned=domain.get("ep", False))


def index_routes(roots, domain):
    from .capture import features, inventory, trajectory

    observations = defaultdict(dict)
    tp = world_size(domain)
    for root in roots:
        record = inventory(root)
        if (
            record["domain"] != domain
            or not record.get("sampled_routes")
            or record["sampled"]
            or record.get("submission_probe")
        ):
            raise ValueError("Routing calibration requires a separate route-only capture of the same deployment.")
        for call in record["calls"]:
            folder = root / call["folder"]
            prompts = tuple(r["prompt_digest"] for r in call["requests"])
            steps = trajectory(folder, domain)
            ranks = [read(folder / f"expert-routes-rank{r}.json") for r in range(tp)]
            inputs = [read(folder / f"sample-inputs-rank{r}.json") for r in range(tp)]
            if any(set(ids) != set(ranks[0]) for ids in [*ranks, *inputs]):
                raise ValueError("Route and token samples disagree across ranks.")
            for bid in ranks[0]:
                routes = {str(r): values[bid] for r, values in enumerate(ranks)}
                validate(routes, domain)
                if "ranks" in steps[bid] and any(
                    row["tokens"] != steps[bid]["ranks"][int(rank)]["dispatch"][1]
                    for rank, layers in routes.items()
                    for row in layers.values()
                ):
                    raise ValueError("Per-source expert assignments disagree with the joint dispatch.")
                key = (prompts, features(steps[bid]), tuple(v[bid] for v in inputs))
                observations[key][digest(routes)] = routes
    return observations


def bind_layer(packet, definitions, layers):
    names = definitions.get(packet["owner"], {}).get("expert_modules", [])
    if not names:
        if packet["expert"]:
            raise ValueError("Routed device work lacks a compiler layer.")
        return None
    (suffix,) = names
    suffix = suffix.removeprefix("L['self'].")
    matches = [v for v in layers if v == suffix or v.endswith("." + suffix)]
    if len(matches) != 1:
        raise ValueError(f"Ambiguous routed compiler layer {suffix!r}.")
    return matches[0]


def compatible_routes(routes, ref, domain):
    validate(routes, domain)
    for rank, layers in ref.items():
        if set(layers) != set(routes[rank]):
            raise ValueError("Expert layers differ from calibration.")
        for layer, base in layers.items():
            row = routes[rank][layer]
            if any(row[k] != base[k] for k in ("tokens", "local", "top_k")) or len(row["counts"]) != len(
                base["counts"]
            ):
                raise ValueError(f"Expert layout or routed token count changed at {layer}.")


def local_load(routes, layer, rank, domain):
    """Count each replica once and retain the local expert order."""
    representatives = sorted({str(min(row["members"])) for row in domain["ranks"]})
    return expert_work(routes, layer, rank, representatives)


def nearest_price(target, groups):
    """Keep all tied observations, including multiple profiles with the same local load."""
    if target in groups:
        return median(groups[target])
    scores = {work: route_distance(target, work) for work in groups}
    best = min(scores.values())
    return median(price for work, prices in groups.items() if scores[work] == best for price in prices)
