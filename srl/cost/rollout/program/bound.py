"""Keep a bound rollout step and its explicit graph on one physical implementation."""

from dataclasses import dataclass

from .pricing import WorkloadPrices
from .replay_schedule import ReplaySchedule
from .replica_steps import dispatch_key as graph_dispatch
from .submission import submission_choice


@dataclass(frozen=True)
class BoundRolloutStep:
    """Keep graph selection identical for the fast scheduler and the explicit DAG."""

    core: WorkloadPrices
    x: tuple
    source: str
    method: str
    replay: ReplaySchedule | None = None

    def evidence(self, regime, routes=None):
        prepared = self.core.prepared.get((tuple(self.x), regime)) if routes is None else None
        if prepared:
            plan, key, priced = prepared
            graph = self.core.rows[key]
        else:
            graph, values = self.core._priced_nodes(self.x, routes=routes)
            key = graph.key
            plan = self.core.schedule_template(graph)
            priced = len(values)
        dispatch = graph_dispatch(self.x)
        price_book = self.core.body
        observed, decision = submission_choice(price_book.get("submission", {}), dispatch, key, regime, self.x)
        return dict(
            graph=plan.identity,
            price_row=key,
            topology=plan.identity,
            operators=len(plan.groups),
            internal_nodes=len(graph["nodes"]) - len(plan.groups),
            guard={
                "exact": "observed_layout",
                "shared": "observed_layout",
                "generated": "validated_interval",
                "approximate": "opt_in_estimate",
            }[self.method],
            source=self.source,
            method=self.method,
            nodes=len(graph["nodes"]),
            participants=len(graph["ends"]),
            priced_slots=priced,
            collectives=sum(len(prices) > 1 for _, prices in graph["nodes"]),
            replay=price_book.get("replay", {}).get(dispatch, {}).get(key),
            submission=observed,
            selected_submission=decision["choice"] if decision else observed,
            lowering=price_book.get("lowering"),
        )

    def estimate(self, regime, routes=None, *, cpp_replay=False):
        if self.replay is not None and regime == "repeated" and routes is None:
            prices = self.core.table(self.replay.order).replay(self.core, self.x)
            if prices is not None:
                return self.replay.evaluate(prices, self.core.quote, self.x, cpp_replay=cpp_replay)
        return self.core.estimate(self.x, routes=routes, regime=regime)

    def execution_graph(self, regime, routes=None):
        return self.core.execution_graph(self.x, routes=routes, regime=regime)
