"""Load a calibrated workload and integrate discrete steps with the simulator."""

import math
from abc import abstractmethod
from collections.abc import Sequence

from srl.profiler.schema import Parallelism

from ..base import RolloutWorkload, ScheduledCostModel, ScheduledRequest
from .submission import SubmissionHistory


def compact(requests):
    n_tokens = sum(q for _, _, q in requests)
    prefills = [(c, q) for c, p, q in requests if c < p]
    extents = [c + q for c, q in prefills]
    decode_ctx = sum(c + q for c, p, q in requests if c >= p)
    return RolloutWorkload.from_step(
        n_tokens,
        sum(k * k for k in extents),
        decode_ctx,
        len(requests),
        sum(extents),
        sum(q * (c + q / 2) for c, q in prefills),
        len(prefills),
    )


class RolloutProgram(ScheduledCostModel[SubmissionHistory]):
    """Common simulator interface for frozen price panels and parameterized graphs."""

    def __init__(self, body, *, allow_approximation=False):
        if type(allow_approximation) is not bool:
            raise ValueError("allow_approximation must be a boolean.")
        self.body = body
        self.allow_approximation = allow_approximation
        domain = body["domain"]
        self.parallelism = Parallelism(tp=domain["tp"], dp=domain.get("dp", 1))
        self.history = SubmissionHistory()
        self._build_runtime()

    @abstractmethod
    def _build_runtime(self):
        """Bind process-local indexes and caches to this copy of the calibration."""

    def for_simulation(self):
        """Share prepared pricing data and give the simulator independent submission history."""
        instance = type(self).__new__(type(self))
        instance.__dict__.update(vars(self))
        instance.history = SubmissionHistory()
        return instance

    def __getstate__(self):
        # Cached closures and graph object identities cannot survive a simulator checkpoint.
        return self.body, self.history, self.parallelism, self.prefill_attention, self.allow_approximation

    def __setstate__(self, state):
        self.body, self.history, self.parallelism, self.prefill_attention, self.allow_approximation = state
        self._build_runtime()

    def new_step_history(self, tp: int) -> SubmissionHistory:
        domain = self.body["domain"]
        if tp != domain["tp"] or domain.get("dp", 1) != 1:
            raise ValueError("One simulator engine needs a matching single-replica TP program.")
        return SubmissionHistory()

    @staticmethod
    def from_artifact(path, parallelism=None, *, allow_approximation=False):
        """Check the program format, integrity and optional physical deployment."""
        from srl.cost.graph.evidence import read

        from .fit import SCHEMA
        from .pricing import WorkloadPrices
        from .runtime import ParameterizedRolloutProgram

        artifact = read(path)
        schema = artifact.get("schema")
        if schema == SCHEMA:
            result = ParameterizedRolloutProgram(artifact, allow_approximation=allow_approximation)
        elif schema == WorkloadPrices.SCHEMA:
            if allow_approximation:
                raise ValueError("Approximate lowering requires a parameterized rollout program.")
            result = WorkloadPrices(artifact)
        else:
            raise ValueError(f"Unsupported rollout program schema {schema!r}.")
        domain = result.body["domain"]
        if parallelism is not None and (domain["tp"], domain.get("dp", 1), 1, 1) != (
            parallelism.tp,
            parallelism.dp,
            parallelism.pp,
            parallelism.cp,
        ):
            raise ValueError("Workload calibration uses a different deployment.")
        if parallelism is not None:
            result.parallelism = parallelism
        return result

    def scheduled_time(
        self, requests: Sequence[ScheduledRequest], history: SubmissionHistory
    ) -> tuple[float, SubmissionHistory]:
        return self._quote_schedule(self._scheduled_seconds, requests, history)

    @staticmethod
    def _quote_schedule(price_step, requests, history):
        if not requests:
            return 0.0, history
        after = history.copy()
        seconds = price_step(requests, after)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid scheduled step time {seconds!r}.")
        return seconds, after

    @abstractmethod
    def _scheduled_seconds(self, requests: Sequence[ScheduledRequest], history: SubmissionHistory) -> float:
        """Price a nonempty schedule, updating only this quote's private history."""

    def decode_segment_time(self, n_d, ctxsum, k):
        history = self.history.copy()
        return sum(
            self.predict(RolloutWorkload.from_step(n_d, 0, ctxsum + i * n_d, n_d), history=history)
            for i in range(k)
        )

    def decode_steps_within(self, n_d, ctxsum, budget):
        if n_d <= 0:
            return 0
        total = 0.0
        count = 0
        history = self.history.copy()
        while total < budget:
            try:
                step = RolloutWorkload.from_step(n_d, 0, ctxsum + count * n_d, n_d)
                seconds = self.predict(step, history=history)
            except ValueError:
                if count:
                    break
                raise
            if total + seconds > budget:
                break
            total += seconds
            count += 1
        return count

    def decode_saturated_steps(self, n_d, ctxsum, k):
        return 0
