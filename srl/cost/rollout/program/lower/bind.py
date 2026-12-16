"""Select support, validate held-out prices and publish a complete bound rollout step."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ..coverage import MissingGraph, MissingPrice, NeedCalibration, request
from ..layout import StepLayout
from ..pricing import WorkloadPrices
from ..submission import price_state
from . import Rebinding, prefill, replay
from .bank import PriceRow
from .parametric import nearby_prefills, prefill_interval, prefill_widths, support
from .regions import verify_regions


@dataclass(frozen=True, eq=False)
class Anchor:
    layout: StepLayout
    model: WorkloadPrices
    graph: PriceRow
    values: dict
    source: str

    @property
    def size(self):
        return self.layout.ranks[0].padded


def _cadence(anchors, layout, row_key):
    """Retain joint samples, including compilation variability, for the chosen issue sequence."""
    if not any("submission" in a.model.body for a in anchors):
        return None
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
        offsets_us={layout.dispatch: {row_key: table["repeated"][0]}},
        regimes_us={layout.dispatch: {row_key: table}},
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
        observed = plan.times(a.graph.cells, a.values, None)
        predicted = plan.times(a.graph.cells, {**a.values, **values}, None)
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
    key = graph.key
    bank = dict(
        labels=labels,
        variants={layout.dispatch: [[list(layout.features[4:]), key]]},
    )
    submission = _cadence([anchors[i] for i in choices], layout, key)
    evidence.update(
        submission_states=submission["calibration_states"] if submission else {},
        payload_bytes=dict(Counter(str(c["bytes"]) for c in channels)),
        dispatches=[a.layout.dispatch for a in anchors],
        sources=list(dict.fromkeys(a.source for a in anchors)),
        coverage=coverage,
        graph=graph.binding.plan.identity,
        price_row=key,
        launch_support=[anchors[i].layout.dispatch for i in choices],
        expert_policy="empirical" if anchors[0].model.bank.get("experts") else None,
    )
    body = dict(
        domain=program.body["domain"],
        prices=prices,
        bank=bank,
        lowering=evidence,
    )
    if submission is not None:
        body["submission"] = submission
    return WorkloadPrices.for_quote(body, graph, program.templates)


def observed(program, index, signature):
    """Keep price evidence local to a single measurement panel and physical layout."""
    model = program.panels[index]
    layout = program.index[signature][index]
    graph, values = model._priced_nodes(layout.features)
    return Anchor(layout, model, graph, values, program.source(index))


def _width_interval(program, layout, width):
    """Keep both observations in one panel with a common host launch sequence."""
    nearest = {}
    for item, side, distance in prefill_widths(layout, program.descriptors.values()):
        for i in program.index[item.signature]:
            model = program.panels[i]
            if model.bank.get("experts"):
                continue
            variants = model.bank["variants"][item.dispatch]
            bindings = {model.rows[key].binding.key for _, key in variants}
            if len(bindings) != 1:
                continue
            pair = nearest.setdefault((i, bindings.pop()), [None, None])
            if pair[side] is None or distance < pair[side][0]:
                pair[side] = (distance, item)
    options = [
        ((width not in program.body["panels"][i]["widths"], a[0] + b[0], i), a[1], b[1])
        for (i, _), (a, b) in nearest.items() if a and b
    ]
    if not options:
        return ()
    (_, _, index), left, right = min(options, key=lambda option: option[0])
    return tuple(program.observed(index, item.signature) for item in (left, right))


def interpolate(program, layout, width, *, allow_approximation=False):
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
        if not candidates and (pair := _width_interval(program, layout, width)):
            return _publish(program, layout, pair, prefill.interpolate_width(program, layout, pair))
    if not candidates:
        raise NeedCalibration(
            "operator prices for " + layout.dispatch,
            [request("price", reason="no validated rank-local shape interval")],
        )
    anchors = tuple(
        program.observed(program.choose(program.index[other.signature], width), other.signature)
        for other in candidates
    )
    if len({a.graph.binding.plan.identity for a in anchors}) != 1:
        raise MissingGraph("Inconsistent external dependencies for " + layout.dispatch, [request("dependency")])
    if len(anchors) == 2:
        candidate = prefill.approximate(program, layout, anchors)
    else:
        candidate = prefill.rebind(program, layout, anchors, redistributed=redistributed)
    return _publish(program, layout, anchors, candidate)
