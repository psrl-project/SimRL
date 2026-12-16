"""Content-addressed calibration tasks. A layout never supplies timing evidence."""

from __future__ import annotations

from collections import Counter

from srl.cost.graph.evidence import digest


class MissingPrice(ValueError):
    def __init__(self, *reasons, tasks=()):
        super().__init__(*reasons)
        self.tasks = tasks


class NeedCalibration(MissingPrice):
    def __init__(self, reason, tasks=()):
        super().__init__(reason, tasks=tasks)


class MissingGraph(NeedCalibration):
    """The rank program or a public dependency is unavailable for this dispatch."""


class AmbiguousImplementation(MissingPrice):
    """A structural witness can distinguish several observed implementations."""


def request(kind, **spec):
    return {"kind": kind, **spec}


def projection_requests(shapes):
    return [request("projection", rank=rank, shape=list(shape)) for rank, shape in sorted(set(shapes))]


def _arrivals(layout):
    """Suggest a short independent context only when whole prompts and decode ages explain the layout."""
    if layout.representatives:
        return None
    ages = []
    prompts = []
    for c, p, q in layout.ranks[0].rows:
        if c == 0 and q == p:
            ages.append(0)
        elif c >= p and q == 1:
            ages.append(c - p + 1)
        else:
            return None
        prompts.append(p)
    groups = Counter(ages)
    if ages != sorted(ages, reverse=True):
        return None
    return dict(
        waves=[groups[age] for age in range(max(ages), min(ages) - 1, -1)],
        prompt_tokens=prompts,
        minimum_generation_steps=max(ages) + 1,
        verify_layout=True,
    )


class CalibrationQueue:
    """A probe identity excludes step IDs, request identities, durations and client width."""

    def __init__(self, domain):
        self.domain = digest(domain)
        self.tasks = {}
        self.counts = Counter()
        self.contexts = {}

    def add(self, layout, exc):
        tasks = getattr(exc, "tasks", None)
        if not tasks:
            kind = "implementation" if isinstance(exc, (MissingGraph, AmbiguousImplementation)) else "price"
            if isinstance(exc, MissingPrice) and "submission" in str(exc):
                kind = "submission"
            tasks = [request(kind, detail=str(arg)) for arg in exc.args]
        ids = []
        for task in tasks:
            spec = dict(task)
            if spec["kind"] != "projection" and "identity" not in spec:
                spec["dispatch"] = layout.dispatch
                spec["ranks"] = [
                    dict(mode=r.mode, padded=r.padded, rows=r.rows, logits=r.logit_rows, idle=r.idle)
                    for r in layout.ranks
                ]
            key = digest([self.domain, spec])
            self.tasks[key] = spec
            self.counts[key] += 1
            ids.append(key)
            if spec["kind"] != "projection":
                # Equal mixed launch shapes can have different ages at the admission boundary.
                arrivals = _arrivals(layout)
                scope = digest([self.domain, layout.signature, arrivals and arrivals["waves"]])
                entry = self.contexts.setdefault(
                    scope, dict(dispatch=layout.dispatch, independent_inputs=arrivals, tasks=[])
                )
                if key not in entry["tasks"]:
                    entry["tasks"].append(key)
        return sorted(set(ids))

    def recommend(self, layout, evidence):
        """Deduplicate optional verification tasks without suppressing a complete estimate."""
        return self.add(layout, NeedCalibration(layout.dispatch, [evidence["recommendation"]]))

    def report(self):
        return dict(
            deployment=self.domain,
            requests=sum(self.counts.values()),
            distinct=len(self.tasks),
            contexts=list(self.contexts.values()),
            tasks=[dict(id=key, uses=self.counts[key], **self.tasks[key]) for key in sorted(self.tasks)],
        )

    def admission_plan(self, prompt_tokens, steps, *, field="tasks"):
        """Cover unresolved arrival prefixes with full calls, leaving isolated GEMMs to the probe."""
        pending = set()
        dispatches = set()
        startups = []
        paths = []
        for step in steps:
            path = tuple(step["waves"])
            if sum(path) == len(prompt_tokens):
                paths.append(path)
            kinds = {self.tasks[key]["kind"] for key in step.get(field, ())}
            if (
                kinds == {"submission"}
                and step.get("regime") in ("startup", "initial_startup")
                and step.get("method") in ("exact", "shared")
            ):
                # Each cold dispatch must be the first step of its own process.
                count = path[0]
                rest = len(prompt_tokens) - count
                startups.append(dict(dispatch=step["dispatch"], waves=[[count, rest] if rest else [count]]))
            elif kinds - {"projection"}:
                pending.add(path)
                if "dispatch" in step:
                    dispatches.add(step["dispatch"])
        waves = []
        for path in sorted(paths, key=len, reverse=True):
            prefixes = {path[:i] for i in range(1, len(path) + 1)}
            if not pending.isdisjoint(prefixes):
                waves.append(list(path))
                pending.difference_update(prefixes)
        return dict(
            waves=waves,
            startups=startups,
            prompt_tokens=list(prompt_tokens),
            dispatches=sorted(dispatches),
            minimum_generation_steps=max(map(len, waves), default=0),
        )
