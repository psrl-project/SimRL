"""Select support, validate held-out prices and publish a complete bound rollout step."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from srl.cost.graph.evidence import digest

from ..coverage import MissingPrice, NeedCalibration, request
from ..layout import StepLayout
from ..pricing import WorkloadPrices
from ..submission import price_state
from . import Rebinding, prefill, replay
from .parametric import nearby_prefills, prefill_interval, support
from .regions import verify_regions


@dataclass(frozen=True, eq=False)
class Anchor:
    layout: StepLayout
    model: WorkloadPrices
    graph: dict
    values: dict
    source: str

    @property
    def size(self):
        return self.layout.ranks[0].padded


def _cadence(anchors, layout, graph_key):
    """Retain joint samples, including compilation variability, for the chosen issue sequence."""
    if not all("submission" in a.model.body for a in anchors):
        raise MissingPrice("submission cadence for " + layout.dispatch)
    table, states = {}, {}
    regimes = ["startup", "first_dispatch", "initial_startup", "initial_first_dispatch", "repeated"]
    for state in regimes:
        samples = []
        counts = Counter()
        for item in anchors:
            sub = item.model.body["submission"]
            try:
                stamps = item.model._submission_offsets(item.layout.features, item.graph, state)
            except MissingPrice:
                continue
            if stamps is None:
                continue
            samples.append(stamps)
            # Keep the observed compilation history even if pricing used a different sample.
            counts[price_state(sub, item.layout.dispatch, state)] += 1
        if len(samples) >= 2:
            table[state] = samples
            states[state] = dict(counts)
    if "repeated" not in table:
        raise MissingPrice("independent repeated submission cadence for " + layout.dispatch)
    return dict(
        lifecycle="paired",
        offsets_us={layout.dispatch: {graph_key: table["repeated"][0]}},
        regimes_us={layout.dispatch: {graph_key: table}},
        calibration_states=states,
    )


def _validation(anchors, held_out):
    """Replay two withheld price vectors, holding their topology and releases fixed."""
    rows = []
    for i, values in held_out.items():
        if not values:
            continue
        a = anchors[i]
        fixed = a.model._submission_offsets(a.layout.features, a.graph, "repeated")
        actual = a.model._scheduled_ranks(a.graph, a.values, fixed)
        replay = a.model._scheduled_ranks(a.graph, {**a.values, **values}, fixed)
        if not set(values) <= a.values.keys() or any(x <= 0 for x in actual):
            raise ValueError("Invalid holdout price support.")
        errors = [abs(p / v - 1) for p, v in zip(replay, actual, strict=True)]
        device = a.model._scheduled_ranks(a.graph, a.values, None)
        counterfactual = a.model._scheduled_ranks(a.graph, {**a.values, **values}, None)
        device_errors = [abs(p / v - 1) for p, v in zip(counterfactual, device, strict=True)]
        plan = a.model.schedule_template(a.graph)
        observed = plan.times(a.graph, a.values, None)
        predicted = plan.times(a.graph, {**a.values, **values}, None)
        changes = [
            (abs(x.service - y.service), j)
            for j, (x, y) in enumerate(zip(observed, predicted, strict=True))
        ]
        largest, slot = max(changes)
        info = dict(
            largest_operator=dict(
                topology=plan.identity, slot=slot, difference_us=largest,
                owners=plan.order.resources[slot],
            ),
            max_operator_contribution=largest / (1000 * max(device)),
            max_device_relative=max(device_errors),
            dispatch=a.layout.dispatch,
            repriced=len(values),
            reference_ms=actual,
            interpolated_ms=replay,
            max_relative=max(errors),
        )
        rows.append(info)
    return rows


def _check_prices(layout, anchors, held_out):
    validation = _validation(anchors, held_out)
    if any(
        max(v["max_relative"], v["max_device_relative"], v["max_operator_contribution"]) >= 0.05
        for v in validation
    ):
        raise NeedCalibration(
            "Unstable local price interval for " + layout.dispatch,
            [request("price", reason="failed joint price holdout", validation=validation)],
        )
    return dict(price_validation=validation, withheld=[anchors[i].layout.dispatch for i in held_out])


def _publish(program, layout, anchors, candidate: Rebinding):
    graph, labels, prices = candidate.graph, candidate.labels, candidate.prices
    evidence = candidate.evidence.copy()
    choices = candidate.choices
    if candidate.held_out is not None:
        evidence.update(_check_prices(layout, anchors, candidate.held_out))
    size = layout.ranks[0].padded
    coverage = verify_regions(graph, labels, program.program.ranks)
    channels = program.program.channels(layout, graph, labels)
    for anchor in anchors:
        reference = program.program.channels(anchor.layout, anchor.graph, anchor.model.labels)
        for actual, observed in zip(channels, reference, strict=True):
            if (actual["operation"], actual["members"]) != (observed["operation"], observed["members"]):
                raise NeedCalibration("Changed collective sequence.", [request("communication", **actual)])
            if actual["bytes"] * anchor.size != observed["bytes"] * size and actual["bytes"] != observed["bytes"]:
                raise NeedCalibration("Unverified collective payload.", [request("communication", **actual)])
    key = digest(graph)
    bank = dict(
        labels=labels,
        graphs={key: graph},
        variants={layout.dispatch: [[list(layout.features[4:]), key]]},
    )
    submission = _cadence([anchors[i] for i in choices], layout, key)
    evidence.update(
        submission_states=submission["calibration_states"],
        payload_bytes=dict(Counter(str(c["bytes"]) for c in channels)),
        dispatches=[a.layout.dispatch for a in anchors],
        sources=list(dict.fromkeys(a.source for a in anchors)),
        coverage=coverage,
        graph=key,
        launch_support=[anchors[i].layout.dispatch for i in choices],
        expert_policy="empirical" if anchors[0].model.bank.get("experts") else None,
    )
    body = dict(
        domain=program.body["domain"],
        prices=prices,
        bank=bank,
        submission=submission,
        lowering=evidence,
    )
    result = WorkloadPrices(dict(schema="workload.prices.v1", body=body, sha256=digest(body)))
    result.templates = program.templates
    return result


def observed(program, index, layout):
    """Keep price evidence local to a single measurement panel and physical layout."""
    model = program.panels[index]
    graph, values = model._priced_nodes(layout.features)
    return Anchor(layout, model, graph, values, program.source(index))


def lower(program, layout, width, *, allow_approximation=False):
    if replay.single_token(layout):
        anchors = replay.support(program, layout, width)
        return _publish(program, layout, anchors, replay.rebind(program, layout, anchors))
    candidates = support(layout, program.descriptors.values())
    redistributed = False
    if not candidates and allow_approximation:
        candidates = nearby_prefills(layout, program.descriptors.values())
        if not candidates:
            candidates = prefill_interval(layout, program.descriptors.values())
            redistributed = bool(candidates)
    if not candidates:
        raise NeedCalibration(
            "physical implementation for " + layout.dispatch,
            [request("implementation", reason="no validated rank-local shape interval")],
        )
    anchors = tuple(
        program.observed(program.choose(program.index[other.signature], width), other) for other in candidates
    )
    if len(anchors) == 2:
        candidate = prefill.approximate(program, layout, anchors)
    else:
        candidate = prefill.rebind(program, layout, anchors, redistributed=redistributed)
    return _publish(program, layout, anchors, candidate)
