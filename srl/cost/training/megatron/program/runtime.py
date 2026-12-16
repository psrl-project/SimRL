"""Bind a portable training program to prospective layouts and report uncovered operations."""

from __future__ import annotations

import gzip
import json
from collections import Counter, OrderedDict, defaultdict
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from srl.cost.graph.evidence import digest

from . import interfaces
from .blocks import schedule, validate_inventory
from .bound import BoundTrainingStep
from .calibration import add_visit, shape_key
from .fit import SCHEMA, calibration_identity
from .layout import StepLayout
from .lower import ScheduleUnit, lower_unit
from .pipeline import Pipeline
from .pipeline.pricing import PipelinePrices
from .ports import TransferCache
from .pricing import PriceSurface, joint_panels, price_position, request
from .record import inventory, normalize, read, shapes_for, steps
from .routing import Routing
from .schedule import ScheduleEvaluator
from .supplement import validate_offload_prices
from .timeline import Timeline


class TrainingProgram:
    """Stateless prediction with reusable topology and independent joint price columns."""

    def __init__(
        self,
        data: dict,
        *,
        template: TrainingProgram | None = None,
        units: dict[str, ScheduleUnit] | None = None,
    ):
        if data.get("schema") != SCHEMA:
            raise ValueError(f"Rebuild the training program as {SCHEMA} from native and timing records.")
        self.config = data["deployment"]
        self.ranks = data["ranks"]
        self.replicas = validate_inventory(self.ranks, self.config)
        if ("pipeline" in data) != (self.config.get("pp", 1) > 1):
            raise ValueError("Deployment and pipeline inventory disagree.")
        self.identity = calibration_identity(data)
        if data["identity"] != self.identity:
            raise ValueError("Invalid training calibration fingerprint.")
        self.data = data
        self.specs = data["units"]
        # Physical extents and price columns are bound by the owning program. Only
        # rank ownership, local issue order and compiler origins determine the DAG.
        runtime_axes = ("micro_batch_size", "num_microbatches", "warmup")
        self.topology = digest(
            dict(
                policy={k: v for k, v in self.config.items() if k not in runtime_axes},
                lines={key: spec["lines"] for key, spec in self.specs.items()},
                owners=[(r["mesh"], r["layers"], r["placement"], r.get("compiler")) for r in self.ranks],
                links=data.get("pipeline", {}).get("links"),
            )
        )
        self.samples = frozenset(data["samples"])
        if data.get("pricing") != "joint":
            raise ValueError("Unknown training price aggregation policy.")
        self.routing = Routing(data) if "route_prior" in data else None
        if bool(self.routing) != any("experts" in row for rank in self.ranks for row in rank["layers"]):
            raise ValueError("Routed training requires an independently calibrated expert distribution.")
        self.trials = len(data["prices"]["begin"]["samples"])
        if template is not None:
            if units is not None or template.topology != self.topology:
                raise ValueError("A symbolic width requires a compatible measured operator order.")
            units = template.units
        if units is not None and set(units) != set(self.specs):
            raise ValueError("A stored training graph must cover exactly the deployed units.")
        self.units = {} if units is None else units.copy()
        self.tensor_sites = lru_cache(maxsize=512)(self._check_tensors)
        self.surfaces = {}
        self.timelines = OrderedDict()
        self.schedules = OrderedDict()
        self.plans = OrderedDict()
        self.transfers = TransferCache()
        self.pipeline = PipelinePrices(data["pipeline"], self.ranks, self.trials) if "pipeline" in data else None
        self.cache = OrderedDict()
        self.experts = {}
        if not self.trials:
            raise ValueError("Missing simultaneous training prices.")
        validate_offload_prices(data, self.trials)
        entries = schedule(self.config["num_microbatches"])
        if {entry.unit for entry in entries} != self.specs.keys() or self.specs.keys() != data["prices"].keys():
            raise ValueError("The schedule, execution units and price table must have identical coverage.")
        for block in entries:
            key = block.unit
            if key in self.surfaces:
                continue
            spec = self.specs[key]
            if "interfaces" not in spec or (block.variable and not spec["interfaces"]):
                raise ValueError(f"Missing module tensor rules in {key!r}.")
            if key not in self.units:
                self.units[key] = lower_unit(block.phase, spec["lines"], self.ranks)
            graph = self.units[key]
            self.surfaces[key] = PriceSurface(
                self.identity, block, graph, data["prices"][key], self.trials, pipeline=self.pipeline is not None
            )
            targets = defaultdict(list)
            for i, (node, slot) in enumerate(zip(graph.graph.nodes, graph.slots, strict=True)):
                if node.family in ("experts", "experts_grad"):
                    r, index = slot.sources[0]
                    targets[r, spec["lines"][r][index]["layer"]].append(i)
            self.experts[key] = Routing.targets(targets)

    def __getstate__(self):
        return self.data

    def __setstate__(self, data):
        self.__init__(data)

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

    def _check_tensors(self, key, geometry):
        spec = self.specs[key]
        shapes_for(spec["axes"], geometry)
        return len(interfaces.materialize(spec, geometry))

    def _plan(self, count):
        if not self.pipeline:
            return None
        if count not in self.plans:
            self.plans[count] = Pipeline(self.ranks, count)
            if len(self.plans) > 32:
                self.plans.popitem(last=False)
        self.plans.move_to_end(count)
        return self.plans[count]

    def _schedule(self, count):
        if count not in self.schedules:
            self.schedules[count] = ScheduleEvaluator(schedule(count), self.units, self._plan(count))
            if len(self.schedules) > 32:
                self.schedules.popitem(last=False)
        self.schedules.move_to_end(count)
        return self.schedules[count]

    def _timeline(self, count):
        if count not in self.timelines:
            self.timelines[count] = Timeline(schedule(count), self.units, self._plan(count))
            if len(self.timelines) > 2:
                self.timelines.popitem(last=False)
        self.timelines.move_to_end(count)
        return self.timelines[count]

    def cache_info(self):
        """Expose topology, schedule and numeric cache reuse separately."""
        return dict(
            units=len(self.units),
            schedules=len(self.schedules),
            expanded=len(self.timelines),
            results=len(self.cache),
            bindings=self.tensor_sites.cache_info()._asdict(),
            transfers=self.transfers.info(),
        )

    def predict(self, rows, *, explain=False, seen=None, allow_approximation=False):
        """Reuse only identical physical workloads. The caller owns the optional first visit history."""
        layout = self.bind(rows.ranks if isinstance(rows, StepLayout) else rows)
        return self._predict_bound(layout, explain=explain, seen=seen, allow_approximation=allow_approximation)

    def _predict_bound(self, layout, *, explain=False, seen=None, allow_approximation=False):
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
            topology=self.topology,
            schedule_id=digest(["1f1b" if self.pipeline else "sequential", self.topology, layout.count]),
            rank_count=len(self.ranks),
            microbatches=layout.count,
            calibrated_microbatches=self.config["num_microbatches"],
            layers_per_rank=len(self.ranks[0]["layers"]),
            step_boundaries_checked=False,
            tensor_interfaces=0,
        )
        if "width_sources" in self.data:
            coverage["width_sources"] = self.data["width_sources"]
        for block in schedule(layout.count):
            key = block.unit
            if key not in self.surfaces:
                gap = request(self.identity, "execution_unit", block=key)
                requests[gap["id"]] = gap
                continue
            geometry = block.geometry(layout)
            surface = self.surfaces[key]
            position = price_position(block, layout.count, self.config["num_microbatches"])
            prices, missing, method = surface.quote(geometry, micro=position)
            if allow_approximation and method == "absent" and block.variable and not self.routing:
                estimate = surface.extrapolate(geometry, micro=position)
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
            coverage["tensor_interfaces"] += self.tensor_sites(key, tuple(geometry))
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
        if self.pipeline:
            plan = self._plan(layout.count)
            columns, gaps, link_methods = self.pipeline.quote(self.identity, plan, layout)
            requests.update(gaps)
            observations.extend(columns)
            depths = [len(r["layers"]) for r in self.ranks]
            coverage.update(
                layers_per_rank=depths,
                stages=plan.stages,
                schedule="1f1b",
                transactions=len(plan.exchanges),
                priced_transactions=len(columns),
                link_methods=link_methods,
                messages=sum(int(op.forward is not None) + int(op.backward is not None) for op in plan.exchanges),
            )
        coverage["methods"] = dict(methods)
        if requests:
            return BoundTrainingStep(self, layout, coverage, tuple(requests.values()), None, None, routing)
        calls = self._schedule(layout.count)
        panels, weights = joint_panels(observations, self.data.get("trial_weights"))
        coverage["trial_rows"] = self.trials
        coverage["joint_scenarios"] = len(panels[0])
        coverage["port_clocks"] = calls.clock_count
        coverage["pricing"] = "joint"
        coverage["step_boundaries_checked"] = True
        if routing:
            coverage["routed_layer_groups"] = sum(len(row[1]) for row in routing.values())
        return BoundTrainingStep(self, layout, coverage, (), calls, panels, routing, weights)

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
                if block.unit not in self.specs:
                    raise ValueError(f"Missing execution unit for {block.unit!r}.")
                spec = self.specs[block.unit]
                lines, template, dims = normalize(block, batch, ranks, j)
                fields += len(interfaces.verify(spec, batch, j, block, lines, block.geometry(layout)))
                if template != spec["lines"] or shapes_for(spec["axes"], block.geometry(layout)) != dims:
                    raise ValueError(f"Different launch order, members or shapes in {block.unit!r}.")
                expected.append(digest([block.unit, spec["lines"], shapes_for(spec["axes"], block.geometry(layout))]))
                observed.append(digest([block.unit, template, dims]))
            if self.pipeline:
                for op in self._plan(layout.count).exchanges:
                    spec = self.pipeline.describe(op, layout)
                    row = batch[op.left]["links"][op.name]
                    expected.append(digest([op.name, spec["tensors"], spec["implementation"]]))
                    observed.append(digest([op.name, [row["forward"], row["backward"]], row["implementation"]]))
                if observed != expected:
                    raise ValueError("Different pipeline tensor or transport in the structural witness.")
            checks.append(
                dict(
                    expected=digest(expected),
                    observed=digest(observed),
                    nodes=len(self._timeline(layout.count).order),
                    tensor_interfaces=fields,
                )
            )
        return checks
