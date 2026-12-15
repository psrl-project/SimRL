"""Use the same prospective training program in the SimRL discrete event simulator."""

from __future__ import annotations

from pathlib import Path

from srl.profiler.schema import ModelDescriptor

from ...base import (
    TrainingCostEstimate,
    TrainingCostModel,
    TrainingLatencyModel,
    TrainingOutOfDomainError,
    TrainingParallelism,
    TrainingWorkload,
)
from ...fixed import FixedTrainingMemory
from ...optimizer_offload import placement_digest
from .layout import StepLayout
from .library import TrainingLibrary
from .runtime import TrainingProgram


class MissingTrainingPrices(TrainingOutOfDomainError):
    """Expose actionable probes to a search or simulation caller without returning a partial time."""

    def __init__(self, requests):
        self.requests = requests
        query = requests[0]
        super().__init__(f"{len(requests)} missing training prices. First gap: {query['kind']} in {query['block']}.")


class ProgramLatency(TrainingLatencyModel):
    """Resolve rank layouts directly from an actual simulator workload."""

    def __init__(self, program: TrainingProgram | TrainingLibrary, *, allow_approximation=False):
        if type(allow_approximation) is not bool:
            raise ValueError("allow_approximation must be a boolean.")
        self.library = program if isinstance(program, TrainingLibrary) else TrainingLibrary([program])
        self.program = self.library.reference
        self.allow_approximation = allow_approximation

    def result(self, workload: TrainingWorkload, parallelism: TrainingParallelism, histories=None) -> dict:
        program = self.program
        try:
            layout = StepLayout.from_workload(
                workload, parallelism, program.config, program.replicas, ranks=program.ranks
            )
            program = self.library.select_bound(layout)
            if workload.optimizer_placements and workload.optimizer_placements != tuple(
                placement_digest(r["placement"]) for r in program.ranks
            ):
                raise ValueError("Optimizer tensor placements differ from the calibration.")
        except ValueError as exc:
            raise TrainingOutOfDomainError(str(exc)) from exc
        additions = ()
        if histories is None:
            result = program._predict_bound(layout, allow_approximation=self.allow_approximation)
        else:
            known = set(program.data.get("visits", {}).get("warmed", ()))
            known.update(histories.get(program.identity, ()))
            # A prospective scheduling query must not warm a shape.
            prospect = set(known)
            result = program._predict_bound(layout, seen=prospect, allow_approximation=self.allow_approximation)
            additions = tuple(sorted(prospect.difference(known)))
        if not result["complete"]:
            raise MissingTrainingPrices(result["unpriced"])
        return dict(result, program=program.identity, new_shapes=additions)

    def predict(self, workload, parallelism) -> float:
        return self.result(workload, parallelism)["total_s"]


class ProgramTrainingCost(TrainingCostModel):
    """Expose measured joint timing scenarios alongside a separately specified memory model."""

    def __init__(self, latency_model, memory_model, model, *, track_visits=False):
        super().__init__(latency_model, memory_model, model)
        self.histories = {} if track_visits else None

    def for_simulation(self):
        """Share immutable programs but start each candidate with an independent shape history."""
        return type(self)(self.latency_model, self.memory_model, self.model, track_visits=self.histories is not None)

    def commit_step(self, estimate: TrainingCostEstimate) -> None:
        """Advance shape history only when the simulator has accepted the step."""
        if self.histories is None:
            return
        key = estimate.diagnostics["program"]
        self.histories.setdefault(key, set()).update(estimate.diagnostics["new_shapes"])

    @classmethod
    def from_artifact(
        cls, path, parallelism=None, *, peak_memory_bytes=0, track_visits=False, allow_approximation=False
    ):
        library = path if isinstance(path, TrainingLibrary) else TrainingLibrary.load(path)
        program = library.reference
        cfg = program.config
        model = program.ranks[0]["model"]
        if parallelism is not None and any(
            getattr(parallelism, axis) != cfg.get(axis, 1) for axis in ("tp", "pp", "dp", "cp", "ep")
        ):
            raise TrainingOutOfDomainError("The training program and simulator meshes differ.")
        descriptor = ModelDescriptor(
            name=Path(cfg["checkpoint"]).name,
            architecture=(model.get("architectures") or [model.get("model_type")])[0],
            num_layers=model["num_hidden_layers"],
            hidden_size=model.get("hidden_size"),
            num_attention_heads=model.get("num_attention_heads"),
            num_query_groups=model.get("num_key_value_heads"),
            extra=model,
        )
        return cls(
            ProgramLatency(library, allow_approximation=allow_approximation),
            FixedTrainingMemory(peak_memory_bytes),
            descriptor,
            track_visits=track_visits,
        )

    def estimate(self, workload, parallelism):
        result = self.latency_model.result(workload, parallelism, self.histories)
        diagnostics = dict(
            tp=parallelism.tp,
            dp=parallelism.dp,
            ep=parallelism.ep,
            cp=parallelism.cp,
            pp=parallelism.pp,
            micro_batch_size=workload.micro_batch_size,
            schedule=workload.schedule,
            recompute=workload.recompute,
            program=result["program"],
            new_shapes=result["new_shapes"],
            coverage=result["coverage"],
            nodes=result["nodes"],
            rank_s=result["rank_s"],
            phase_max_rank_s=result["phase_max_rank_s"],
            memory_source="fixed",
        )
        if "pipeline" in result:
            diagnostics["pipeline"] = result["pipeline"]
        if estimates := result["coverage"].get("approximations"):
            diagnostics["extrapolation_notes"] = [
                f"Microbatch {a['microbatch']} {a['request']['block']} extrapolated from "
                f"{a['interval']} mean rows (anchor {a['anchor']})."
                for a in estimates
            ]
        return TrainingCostEstimate(
            latency_s=result["total_s"],
            peak_memory_bytes=self.memory_model.predict(workload, parallelism),
            diagnostics=diagnostics,
        )
