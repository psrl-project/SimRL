"""Load a calibrated workload and integrate discrete steps with the simulator."""

from abc import abstractmethod

from srl.cost.graph.evidence import read
from srl.profiler.schema import Parallelism

from .base import RolloutCostModel, RolloutWorkload
from .submission_cadence import SubmissionHistory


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


def expert_work(routes, layer, rank, replicas):
    owners = routes[rank][layer]["local"]
    values = [routes[r][layer]["counts"] for r in replicas]
    return tuple(sum(v[e] for v in values) for e in owners)


def distance(a, b):
    return (
        abs(sum(a) - sum(b)),
        sum(abs(x - y) for x, y in zip(sorted(a), sorted(b), strict=True)),
        sum(abs(x - y) for x, y in zip(a, b, strict=True)),
    )


class CompiledInference(RolloutCostModel):
    """Common simulator interface for frozen price panels and parameterized graphs."""

    python_engine_only = True

    def __init__(self, body):
        self.body = body
        domain = body["domain"]
        self.parallelism = Parallelism(tp=domain["tp"], dp=domain.get("dp", 1))
        self.history = SubmissionHistory()
        self._build_runtime()

    @abstractmethod
    def _build_runtime(self):
        """Bind process-local indexes and caches to this copy of the calibration."""

    def __getstate__(self):
        # Cached closures and graph object identities cannot survive a simulator checkpoint.
        return self.body, self.history, self.parallelism, self.prefill_attention

    def __setstate__(self, state):
        self.body, self.history, self.parallelism, self.prefill_attention = state
        self._build_runtime()

    def new_step_history(self, tp):
        domain = self.body["domain"]
        if tp != domain["tp"] or domain.get("dp", 1) != 1:
            raise ValueError("One simulator engine needs a matching single-replica TP program.")
        return SubmissionHistory()

    @staticmethod
    def from_artifact(path, parallelism=None):
        """Check the program format, integrity and optional physical deployment."""
        from .workload_cost import WorkloadPrices
        from .workload_program import SCHEMA, GraphProgram

        artifact = read(path)
        schema = artifact.get("schema")
        if schema == SCHEMA:
            result = GraphProgram(artifact)
        elif schema == "workload.prices.v1":
            result = WorkloadPrices(artifact)
        else:
            raise ValueError(f"Unsupported compiled inference schema {schema!r}.")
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

    def decode_coeffs(self, n_d, ctxsum):
        raise ValueError("Use discrete calibrated decode steps.")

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
