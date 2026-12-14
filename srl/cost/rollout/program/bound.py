"""Keep a bound rollout step and its explicit graph on one physical implementation."""

from dataclasses import dataclass

from .pricing import WorkloadPrices
from .replay_schedule import RepeatedReplay
from .replica_steps import dispatch_key as graph_dispatch
from .submission import price_state


@dataclass(frozen=True)
class BoundRolloutStep:
    """Keep graph selection identical for the fast scheduler and the explicit DAG."""

    core: WorkloadPrices
    x: tuple
    source: str
    method: str
    replay: RepeatedReplay | None = None

    def evidence(self, regime, routes=None):
        graph, values = self.core._priced_nodes(self.x, routes=routes)
        key = self.core.graph_keys[id(graph)]
        dispatch = graph_dispatch(self.x)
        price_book = self.core.body
        return dict(
            graph=key,
            source=self.source,
            method=self.method,
            nodes=len(graph["nodes"]),
            participants=len(graph["ends"]),
            priced_slots=len(values),
            collectives=sum(len(prices) > 1 for _, prices in graph["nodes"]),
            replay=price_book.get("replay", {}).get(dispatch, {}).get(key),
            submission=price_state(price_book.get("submission", {}), dispatch, regime),
            lowering=price_book.get("lowering"),
        )

    def estimate(self, regime, routes=None, *, cpp_replay=False):
        if self.replay is not None and regime == "repeated" and routes is None:
            times = self.replay.estimate(self.x, cpp_replay=cpp_replay)
            if times is not None:
                return times
        return self.core.estimate(self.x, routes=routes, regime=regime)

    def execution_graph(self, regime, routes=None):
        return self.core.execution_graph(self.x, routes=routes, regime=regime)
