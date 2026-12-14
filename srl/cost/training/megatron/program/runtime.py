"""Bind a portable training program to prospective layouts and report uncovered operations."""

from __future__ import annotations

import gzip
import json
from collections import Counter, OrderedDict, defaultdict
from copy import deepcopy
from pathlib import Path

from srl.cost.graph.evidence import digest

from . import interfaces
from .blocks import schedule, validate_inventory
from .bound import BoundTrainingStep
from .fit import SCHEMA
from .layout import StepLayout
from .lower import lower_fragment
from .pricing import PriceSurface, joint_scenarios, request
from .record import inventory, normalize, read, shapes_for, steps
from .routing import Routing
from .supplement import validate_offload_prices
from .timeline import Timeline
from .visits import add_visit, shape_key


class TrainingProgram:
    """Stateless prediction with reusable topology and independent joint price columns."""

    def __init__(self, data: dict):
        self.config = data["deployment"]
        self.ranks = data["ranks"]
        self.replicas = validate_inventory(self.ranks, self.config)
        self.identity = digest(dict(blocks=data["blocks"], ranks=self.ranks, deployment=self.config))
        if data["schema"] != SCHEMA or data["identity"] != self.identity:
            raise ValueError("Invalid training program schema or structure fingerprint.")
        self.data = data
        self.blocks = data["blocks"]
        self.samples = frozenset(data["samples"])
        if data.get("pricing") != "joint":
            raise ValueError("Unknown training price aggregation policy.")
        self.routing = Routing(data) if "route_prior" in data else None
        if bool(self.routing) != any("experts" in row for row in self.ranks[0]["layers"]):
            raise ValueError("Routed training requires an independently calibrated expert distribution.")
        self.trials = len(data["prices"]["begin"]["samples"])
        self.fragments = {}
        self.surfaces = {}
        self.timelines = {}
        self.cache = OrderedDict()
        self.experts = {}
        if not self.trials:
            raise ValueError("Missing simultaneous training prices.")
        validate_offload_prices(data, self.trials)
        for block in schedule(self.config["num_microbatches"]):
            key = block.key
            if key in self.fragments:
                continue
            spec = self.blocks[key]
            if "interfaces" not in spec or (block.variable and not spec["interfaces"]):
                raise ValueError(f"Missing module tensor rules in {key!r}.")
            graph = lower_fragment(block, spec["lines"], self.ranks)
            self.fragments[key] = graph
            self.surfaces[key] = PriceSurface(self.identity, block, graph, data["prices"][key], self.trials)
            targets = defaultdict(list)
            for i, (node, slot) in enumerate(zip(graph.graph.nodes, graph.slots, strict=True)):
                if node.family in ("experts", "experts_grad"):
                    r, index = slot.sources[0]
                    targets[r, spec["lines"][r][index]["layer"]].append(i)
            self.experts[key] = targets

    @classmethod
    def load(cls, path: Path | str):
        """Load frozen prices and rules on a machine without a checkpoint or accelerator."""
        file = read(Path(path))
        if file["digest"] != digest(file["program"]):
            raise ValueError("Training artifact integrity failure.")
        return cls(file["program"])

    def save(self, path: Path | str):
        """Publish a new immutable artifact."""
        path = Path(path)
        with gzip.open(path, "xt", compresslevel=4) if path.suffix == ".gz" else path.open("x") as stream:
            json.dump(
                dict(digest=digest(self.data), program=self.data), stream, allow_nan=False, separators=(",", ":")
            )

    def bind(self, rows) -> StepLayout:
        return StepLayout.bind(rows, self.config, self.replicas)

    def _timeline(self, count):
        if count not in self.timelines:
            self.timelines[count] = Timeline(schedule(count), self.fragments)
        return self.timelines[count]

    def predict(self, rows, *, explain=False, seen=None, allow_approximation=False):
        """Reuse only identical physical workloads. The caller owns the optional first visit history."""
        layout = self.bind(rows.ranks if isinstance(rows, StepLayout) else rows)
        first, pending = self._first(layout, seen)
        # Step identity and unpadded sample IDs have no influence once the attention
        # geometry and, for routers, the histogram have been bound.
        geometry = tuple(tuple(m["attention_lengths"]) for r in layout.ranks for m in r["microbatches"])
        route = (
            digest([m.get("token_histogram") for r in layout.ranks for m in r["microbatches"]])
            if self.routing
            else ""
        )
        key = (geometry, route, first, allow_approximation)
        if not explain and key in self.cache:
            self.cache.move_to_end(key)
            result = deepcopy(self.cache[key])
        else:
            result = self._lower(layout, first, allow_approximation).estimate(explain=explain)
            if result["complete"] and not explain:
                self.cache[key] = deepcopy(result)
                if len(self.cache) > 128:
                    self.cache.popitem(last=False)
        if seen is not None and result["complete"]:
            seen.update(pending)
        return result

    def lower(self, rows, *, first_use=frozenset(), allow_approximation=False) -> BoundTrainingStep:
        """Instantiate physical microbatches and all ranks, without profiling the target."""
        layout = self.bind(rows.ranks if isinstance(rows, StepLayout) else rows)
        return self._lower(layout, first_use, allow_approximation)

    def _lower(self, layout, first_use, allow_approximation):
        requests = {}
        methods = Counter()
        observations = []
        routing = {}
        coverage = dict(
            scope="native_intervals",
            rank_count=len(self.ranks),
            microbatches=layout.count,
            layers_per_rank=len(self.ranks[0]["layers"]),
            step_boundaries_checked=False,
            tensor_interfaces=0,
        )
        if "width_sources" in self.data:
            coverage["width_sources"] = self.data["width_sources"]
        for block in schedule(layout.count):
            key = block.key
            if key not in self.surfaces:
                gap = request(self.identity, "schedule_role", block=key)
                requests[gap["id"]] = gap
                continue
            geometry = block.geometry(layout)
            surface = self.surfaces[key]
            prices, missing, method = surface.quote(geometry)
            if allow_approximation and method == "absent" and block.variable and not self.routing:
                estimate = surface.extrapolate(geometry)
                if estimate is not None:
                    prices, support = estimate
                    coverage.setdefault("approximations", []).append(
                        dict(microbatch=block.index, **support, request=missing[0])
                    )
                    missing, method = [], "extrapolated"
            methods[method] += 1
            if missing:
                requests.update((gap["id"], gap) for gap in missing)
                continue
            shapes_for(self.blocks[key]["axes"], geometry)
            coverage["tensor_interfaces"] += len(interfaces.materialize(self.blocks[key], geometry))
            if block.variable and block.index in first_use:
                shape = shape_key(layout.column(block.index))
                evidence = self.data.get("visits", {}).get("premiums", {}).get(shape)
                if evidence is None:
                    gap = request(self.identity, "first_use", block=key, geometry=geometry)
                    requests[gap["id"]] = gap
                    continue
                extra = evidence[block.phase]["delta_s"]
                coverage.setdefault("first_use_s", {})[f"{block.index}/{block.phase}"] = extra
                prices = add_visit(prices, self.surfaces[key].nodes, block.phase, extra)
            if self.routing and block.variable:
                if block.index not in routing:
                    routing[block.index] = self.routing.forecast(layout, block.index)
                costs, exchanges, source = routing[block.index]
                coverage["routes"] = source
                if isinstance(prices, tuple):
                    a, b, alpha = prices
                    prices = (
                        self.routing.adjust(a, self.experts[key], costs),
                        self.routing.adjust(b, self.experts[key], costs),
                        alpha,
                    )
                else:
                    prices = self.routing.adjust(prices, self.experts[key], costs)
            observations.append(prices)
        coverage["methods"] = dict(methods)
        if requests:
            return BoundTrainingStep(self, layout, coverage, tuple(requests.values()), None, None, routing)
        timeline = self._timeline(layout.count)
        costs, weights = joint_scenarios(observations, self.data.get("trial_weights"))
        coverage["trial_rows"] = self.trials
        coverage["joint_scenarios"] = len(costs)
        coverage["pricing"] = "joint"
        coverage["step_boundaries_checked"] = True
        if routing:
            coverage["routed_layer_groups"] = sum(len(row[1]) for row in routing.values())
        return BoundTrainingStep(self, layout, coverage, (), timeline, costs, routing, weights)

    @staticmethod
    def _first(layout, seen):
        if seen is None:
            return (), set()
        first = set()
        pending = set()
        for i in range(layout.count):
            shape = shape_key(layout.column(i))
            if shape not in seen and shape not in pending:
                first.add(i)
                pending.add(shape)
        return tuple(sorted(first)), pending

    def next_step(self, rows, seen: set[str], *, allow_approximation=False) -> BoundTrainingStep:
        """Advance an external shape history only once the step is complete."""
        layout = self.bind(rows.ranks if isinstance(rows, StepLayout) else rows)
        first, pending = self._first(layout, seen)
        step = self._lower(layout, first, allow_approximation)
        if not step.requests:
            seen.update(pending)
        return step

    def evaluate(self, layouts, *, explain=False, track_visits=False, allow_approximation=False):
        """Reject aggregate timing whenever even a single step is missing."""
        from .library import TrainingLibrary

        report = TrainingLibrary([self]).evaluate(
            layouts, explain=explain, track_visits=track_visits, allow_approximation=allow_approximation
        )
        return dict(report, identity=self.identity)

    def verify_structure(self, witness: Path):
        """Compare the generated schedule against separate observations, ignoring all their times."""
        ranks = inventory(witness)
        actual = ranks[0]["deployment"]
        if dict(actual, num_microbatches=self.config["num_microbatches"], warmup=self.config["warmup"]) != self.config:
            raise ValueError("Different training strategy in structural witness.")
        for a, b in zip(ranks, self.ranks, strict=True):
            for field in ("model", "device", "torch_version", "cuda", "layers", "mesh", "placement"):
                if a[field] != b[field]:
                    raise ValueError(f"Different structural witness inventory for {field!r}.")
        checks = []
        for layout, batch in steps(witness, ranks):
            if any(set(m["samples"]) & self.samples for row in layout.ranks for m in row["microbatches"]):
                raise ValueError("A structural witness reused a calibration example.")
            expected, observed = [], []
            fields = 0
            for j, block in enumerate(schedule(layout.count)):
                spec = self.blocks[block.key]
                lines, template, dims = normalize(block, batch, ranks, j)
                fields += len(interfaces.verify(spec, batch, j, block, lines, block.geometry(layout)))
                if template != spec["lines"] or shapes_for(spec["axes"], block.geometry(layout)) != dims:
                    raise ValueError(f"Different launch order, members or shapes in {block.key!r}.")
                expected.append(
                    digest([block.key, spec["lines"], shapes_for(spec["axes"], block.geometry(layout))])
                )
                observed.append(digest([block.key, template, dims]))
            checks.append(
                dict(
                    expected=digest(expected),
                    observed=digest(observed),
                    nodes=len(self._timeline(layout.count).order),
                    tensor_interfaces=fields,
                )
            )
        return checks
