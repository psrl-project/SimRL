"""Resolve execution units and rectangular widths for one training policy."""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

from srl.cost.graph.evidence import digest

from .blocks import schedule
from .layout import StepLayout
from .runtime import TrainingProgram
from .width import interpolate_width


def deployment_identity(program):
    axes = {"micro_batch_size", "num_microbatches", "warmup"}
    environment = ("device", "torch_version", "cuda", "layers", "mesh", "model", "placement")
    return digest(
        dict(
            policy={k: v for k, v in program.config.items() if k not in axes},
            inventory=[{k: r[k] for k in environment} for r in program.ranks],
            links=program.pipeline.links if program.pipeline else None,
        )
    )


class TrainingLibrary:
    """Group calibrated widths and schedules. Never mix model, placement or strategy changes."""

    def __init__(self, programs):
        self.programs = tuple(programs)
        if not self.programs or (len(self.programs) > 1 and len({deployment_identity(p) for p in self.programs}) != 1):
            raise ValueError("A training library must cover one deployment strategy and runtime.")
        self.reference = self.programs[0]
        self.cache = OrderedDict()
        self._width = lru_cache(maxsize=16)(interpolate_width)
        self._schedules = {}
        seen = set()
        for p in self.programs:
            key = (p.config["micro_batch_size"], p.config["num_microbatches"])
            if key in seen:
                raise ValueError("Ambiguous training calibration. Keep one program per width and accumulation count.")
            seen.add(key)
            self._share_schedule(p)

    def __getstate__(self):
        return self.programs

    def __setstate__(self, programs):
        self.__init__(programs)

    def _share_schedule(self, program):
        """Share only immutable orders, leaving shape bindings, histories and prices local."""
        units, plans, timelines, schedules = self._schedules.setdefault(
            program.topology, (program.units, program.plans, program.timelines, program.schedules)
        )
        program.units = units.copy()
        program.schedules = schedules
        for count, timeline in program.timelines.items():
            timelines.setdefault(count, timeline)
        program.plans, program.timelines = plans, timelines

    @classmethod
    def load(cls, path: str | Path):
        """A single file works on its own. A deployment directory contains *.program.json.gz artifacts."""
        path = Path(path)
        paths = sorted(path.glob("*.program.json.gz")) if path.is_dir() else [path]
        return cls(TrainingProgram.load(p) for p in paths)

    def select(self, rows) -> TrainingProgram:
        """Resolve a workload using a native width first, then a compatible pair of bracketing widths."""
        if len(self.programs) == 1:
            return self.reference
        layout = self.reference.bind(rows.ranks if isinstance(rows, StepLayout) else rows)
        return self.select_bound(layout)

    def select_bound(self, layout):
        if len(self.programs) == 1:
            return self.reference
        widths = {len(m["lengths"]) for r in layout.ranks for m in r["microbatches"]}
        if self.reference.config["packing"] == "thd":
            # Segments per pack are not the number of physical packed rows.
            width = self.reference.config["micro_batch_size"]
            if any(p.config["micro_batch_size"] != width for p in self.programs):
                raise ValueError("Separate physical packed widths into different training libraries.")
        elif len(widths) == 1:
            width = widths.pop()
        else:
            raise ValueError("A rectangular training step needs one microbatch width.")
        key = width, layout.count
        if key not in self.cache:
            self.cache[key] = self._choose(*key)
            self._share_schedule(self.cache[key])
            if len(self.cache) > 32:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def _choose(self, width, count):
        keys = {b.unit for b in schedule(count)}
        choices = sorted(
            self.programs,
            key=lambda p: (
                len(keys - p.specs.keys()),
                abs(count - p.config["num_microbatches"]),
                abs(width - p.config["micro_batch_size"]),
                p.identity,
            ),
        )
        for left in choices:
            if keys - left.specs.keys():
                break
            if left.config["micro_batch_size"] == width:
                return left
        for left in choices:
            if keys - left.specs.keys():
                break
            if left.config["micro_batch_size"] >= width or "width_sources" in left.data or left.routing:
                continue
            for right in choices:
                if right.config["micro_batch_size"] <= width or "width_sources" in right.data:
                    continue
                if dict(left.config, micro_batch_size=right.config["micro_batch_size"]) == right.config:
                    return self._width(left, right, width)
        # Let the closest structurally compatible program describe the exact missing units or geometry.
        # The selected surface still checks the segment counts on every rank.
        return choices[0]

    def evaluate(self, layouts, *, explain=False, track_visits=False, allow_approximation=False):
        """Use one seen-shape history per physical program across the prospective workload."""
        result = []
        missing = {}
        suggested = {}
        histories = {}
        for rows in layouts:
            p = self.select(rows)
            seen = histories.setdefault(p.identity, set(p.data.get("visits", {}).get("warmed", ())))
            step = p.predict(
                rows, explain=explain, seen=seen if track_visits else None, allow_approximation=allow_approximation
            )
            for item in step["coverage"].get("approximations", ()):
                query = item["request"]
                suggested[query["id"]] = query
            result.append(dict(step, program=p.identity))
            missing.update((gap["id"], gap) for gap in step["unpriced"])
        if not result:
            raise ValueError("Expected at least one training step.")
        return dict(
            complete=not missing,
            total_s=None if missing else sum(r["total_s"] for r in result),
            requests=list(missing.values()),
            **({"recommendations": list(suggested.values())} if allow_approximation else {}),
            steps=result,
        )
