"""Lower a bounded family of measured launch plans, with separate geometry and backend guards."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations_with_replacement


@dataclass(frozen=True)
class GridRule:
    """A fixed grid or ceil(rows * numerator / tile)."""

    numerator: int
    tile: int

    def __call__(self, rows):
        if not self.tile:
            return self.numerator
        return (rows * self.numerator + self.tile - 1) // self.tile


def _fit(points):
    if len({v for _, v in points}) == 1:
        return GridRule(points[0][1], 0)
    for bit in range(17):
        tile = 1 << bit
        lower = max((v - 1) * tile // x + 1 for x, v in points)
        upper = min(v * tile // x for x, v in points)
        if upper >= lower:
            if upper == lower and lower > 0:
                return GridRule(lower, tile)
            break
    raise ValueError("Unresolved tiling rule.")


@lru_cache(maxsize=4096)
def grid_rule(points):
    """Fit without the closest bracketing examples. Both withheld grid volumes must agree."""
    if len(points) != 6 or any(a[0] >= b[0] for a, b in zip(points, points[1:])) or points[0][0] <= 0:
        raise ValueError("Grid validation requires distinct ordered support.")
    rule = _fit(points[:2] + points[-2:])
    if any(rule(rows) != value for rows, value in points):
        raise ValueError("Independent launch volumes disagree with the candidate rule.")
    return rule


def _family(rank):
    return (
        rank.mode,
        rank.phase,
        rank.logit_rows,
        tuple((c if c < p else -1, c + q >= p, q if c >= p else None) for c, p, q in rank.rows),
    )


def _lines(target, candidates):
    """Group unpadded calls by a common direction through request space."""
    if target.representatives or target.ranks[0].mode not in {"NONE", "PIECEWISE"}:
        return ()
    rank = target.ranks[0]
    if rank.tokens != rank.padded:
        return ()
    lines = defaultdict(dict)
    for item in candidates:
        row = item.ranks[0]
        if item.representatives or _family(row) != _family(rank) or row.tokens != row.padded:
            continue
        delta = row.padded - rank.padded
        if not delta:
            continue
        diff = tuple(b[2] - a[2] for a, b in zip(rank.rows, row.rows, strict=True))
        # A varying prompt axis must grow monotonically with total rows.
        if any(d * delta < 0 for d in diff):
            continue
        key = tuple(Fraction(d, delta) for d in diff)
        lines[key].setdefault(delta, item)
    return lines.values()


def support(target, candidates):
    """Require three measurements on each side, reserving the two interior points for validation."""
    choices = []
    for data in _lines(target, candidates):
        lower = sorted(k for k in data if k < 0)[-3:]
        upper = sorted(k for k in data if k > 0)[:3]
        if len(lower) == len(upper) == 3:
            choices.append((sum(map(abs, lower + upper)), tuple(data[k] for k in lower + upper)))
    if not choices:
        return ()
    return min(choices, key=lambda item: item[0])[1]


def prefill_interval(target, candidates):
    """Bracket total rows when the distribution of whole prompts changes on several axes."""
    rank = target.ranks[0]
    if target.representatives or rank.mode not in {"NONE", "PIECEWISE"}:
        return ()

    def lengths(row):
        if row.tokens != row.padded or row.logit_rows != len(row.rows) or any(c or p != q for c, p, q in row.rows):
            return ()
        return sorted(q for _, _, q in row.rows)

    expected = lengths(rank)
    if not expected:
        return ()
    work = rank.features()[5]
    nearest = {}
    for item in candidates:
        row = item.ranks[0]
        if item.representatives or row.mode != rank.mode or len(row.rows) != len(expected):
            continue
        delta = row.padded - rank.padded
        if not delta or not (other := lengths(row)):
            continue
        # Apply the sparse-prefill bound to the length distribution and causal attention work.
        pairs = row.features()[5]
        if 4 * max(work, pairs) > 5 * min(work, pairs):
            continue
        if any(4 * max(a, b) > 5 * min(a, b) for a, b in zip(expected, other, strict=True)):
            continue
        distance = sum(abs(a - b) for a, b in zip(expected, other, strict=True))
        if delta not in nearest or distance < nearest[delta][0]:
            nearest[delta] = (distance, item)
    lower = sorted(k for k in nearest if k < 0)[-3:]
    upper = sorted(k for k in nearest if k > 0)[:3]
    return tuple(nearest[k][1] for k in lower + upper) if len(lower) == len(upper) == 3 else ()


def prefill_widths(target, candidates):
    """Yield lower and upper price observations by rows, active width and attention work."""

    def work(item):
        r = item.ranks[0]
        if item.representatives or r.mode not in {"NONE", "PIECEWISE"} or r.tokens != r.padded:
            return None
        if r.logit_rows != len(r.rows) or any(c or p != q for c, p, q in r.rows):
            return None
        return (r.tokens, len(r.rows), r.features()[5], r.features()[6])

    point = work(target)
    if not point:
        return
    for item in candidates:
        if item.ranks[0].mode != target.ranks[0].mode or not (coords := work(item)):
            continue
        if coords[1] == point[1]:
            continue
        pairs = list(zip(coords, point, strict=True))
        if any(4 * max(a, b) > 5 * min(a, b) for a, b in pairs):
            continue
        upper = coords[1] > point[1]
        if all(a == b or (a > b) == upper for a, b in pairs[:3]):
            distance = sum(abs(a - b) / b for a, b in pairs[:3])
            yield item, int(upper), distance


def nearby_prefills(target, candidates):
    """Require two nearby whole prompts with matching cache state and request cardinality."""
    rank = target.ranks[0]
    if rank.phase != "prefill" or any(c or q != p for c, p, q in rank.rows):
        return ()
    choices = []
    for data in _lines(target, candidates):
        pair = sorted(data, key=lambda d: (abs(d), d))[:2]
        if len(pair) < 2:
            continue
        neighbors = tuple(data[d] for d in pair)
        # Limit the change for each prompt, even when a large companion hides it in the total.
        if all(
            not c and q == p and 4 * max(q, size) <= 5 * min(q, size)
            for item in neighbors
            for (c, p, q), (_, _, size) in zip(item.ranks[0].rows, rank.rows, strict=True)
        ):
            choices.append((sum(map(abs, pair)), neighbors))
    return min(choices, key=lambda item: item[0])[1] if choices else ()


def differing_regions(graphs, labels):
    """Identify the smallest physical owners whose launch sequences disagree."""
    signatures = []
    for graph, table in zip(graphs, labels, strict=True):
        owners = defaultdict(list)
        for _, packets in graph["nodes"]:
            for pid, _ in packets:
                label = table[pid]
                owners[label[0], label[3]].append(pid)
        signatures.append(owners)
    owners = set().union(*signatures)
    return sorted(k for k in owners if any(record.get(k) != signatures[0].get(k) for record in signatures[1:]))


def _ceil(n, block):
    return (n + block - 1) // block


@lru_cache(maxsize=4096)
def tiled_volume(samples, target, experts=None):
    """Infer a validated block count from individual query rows or padded expert assignments."""

    def bases(queries, tile):
        actual = sum(q for _, q in queries)
        prompt = sum(q for prefill, q in queries if prefill)
        result = [
            _ceil(actual, tile),
            _ceil(prompt, tile),
            sum(_ceil(q, tile) for _, q in queries),
            sum(_ceil(q, tile) for prefill, q in queries if prefill),
        ]
        if experts is not None:
            count, top_k = experts
            result.append(_ceil(actual * top_k + count * (tile - 1), tile))
        return result

    proposals = set()
    for bit in range(14):
        tile = 1 << bit
        candidates = [bases(queries, tile) for queries, _ in samples]
        for i, value in enumerate(bases(target, tile)):
            base = candidates[0][i]
            if not base or samples[0][1] % base:
                continue
            factor = samples[0][1] // base
            if all(c[i] * factor == v for c, (_, v) in zip(candidates, samples, strict=True)):
                proposals.add(value * factor)
    if len(proposals) != 1:
        raise ValueError("No unique per-request or expert blocking rule.")
    return proposals.pop()


@lru_cache(maxsize=4096)
def periodic_volume(points, target, withheld):
    """
    A fusion can sum several rounded grids. Recover a common tile period and increment.

    Require the actual residue to be bracketed by independently sampled sizes, and
    predict the two nearest withheld sizes from other observations of their residues.
    """
    train = [(x, v) for x, v in points if x not in withheld]
    if len(train) < 6 or len({x for x, _ in points}) != len(points):
        raise ValueError("Insufficient independent tiling samples.")
    try:
        rule = _fit(train)
    except ValueError:
        rule = None
    if rule and all(rule(x) == y for x, y in points):
        return rule(target)
    # Fused reductions may concatenate two independently rounded row grids.
    candidates = set()
    for a, b in combinations_with_replacement((1 << i for i in range(14)), 2):
        if all(_ceil(x, a) + _ceil(x, b) == y for x, y in train):
            candidates.add((a, b))
    if candidates and all(_ceil(x, a) + _ceil(x, b) == y for a, b in candidates for x, y in points if x in withheld):
        proposals = {_ceil(target, a) + _ceil(target, b) for a, b in candidates}
        if len(proposals) == 1:
            return proposals.pop()
    for bit in range(13):
        period = 1 << bit
        buckets = defaultdict(list)
        for x, value in train:
            buckets[x % period].append((x, value))
        ticks = {Fraction(y - v, x - n) for group in buckets.values() for (n, v), (x, y) in zip(group, group[1:])}
        if len(ticks) != 1:
            continue
        slope = ticks.pop()
        if slope <= 0 or (slope * period).denominator != 1:
            continue
        peers = buckets.get(target % period, ())
        if not peers or not peers[0][0] < target < peers[-1][0]:
            continue
        if not all(
            x % period in buckets and (v - buckets[x % period][0][1]) == slope * (x - buckets[x % period][0][0])
            for x, v in points
        ):
            continue
        return int(peers[0][1] + (target - peers[0][0]) * slope)
    raise ValueError("No verified periodic launch geometry.")
