"""The verdict a round's kind calls for, computed from what the ledger holds. It advises. A person decides."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from proposal.errors import ProposalError

VERDICTS = ("supported", "not_supported", "needs_human")
_SLACK = 1e-6
"""Relative slack that keeps a change exactly at its threshold from failing on floating point noise. It scales with
the threshold, so it can never make a change of zero hold."""


def _finite(value: Any) -> bool:
    """Whether `value` is a real number a relative change can be computed from."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def prediction_outcome(record: Mapping[str, Any], summary: Mapping[str, Any]) -> dict[str, Any]:
    """
    Compare the record's prediction with the measured rows.

    At every predicted point the treatment's metric moves from the control's in the predicted direction by at least
    `min_relative_change`. At every unchanged point it moves by at most `unchanged_tolerance`.

    Returns:
        dict: `holds`, the per-point `points` and `unchanged` entries `{"control", "treatment", "relative_change",
            "holds"}`, and `problems` for rows or metric values that are missing or not finite numbers, a control
            of zero, and a prediction that names no point where it should help.
    """
    prediction = record["prediction"]
    rows = {row["row_id"]: row for row in summary["rows"]}
    metric, problems = prediction["metric"], []

    def entry(point: str) -> dict[str, Any] | None:
        ids = (f"{point}/{prediction['control']}", f"{point}/{prediction['treatment']}")
        missing = [row_id for row_id in ids if row_id not in rows or metric not in rows[row_id]]
        if missing:
            problems.append(f"The prediction needs {metric} of {missing}, which the summary does not hold.")
            return None
        control, treatment = rows[ids[0]][metric], rows[ids[1]][metric]
        if not (_finite(control) and _finite(treatment)):
            got = [control, treatment]
            problems.append(f"The prediction needs {metric} of {list(ids)} to be finite numbers, not {got}.")
            return None
        if control == 0:
            problems.append(f"The control's {metric} at {point} is zero, so no relative change exists.")
            return None
        return {"control": control, "treatment": treatment, "relative_change": (treatment - control) / abs(control)}

    if not prediction["points"]:
        problems.append("The prediction names no point where it should help.")
    points, unchanged = {}, {}
    for point in prediction["points"]:
        found = entry(point)
        if found is not None:
            change = found["relative_change"]
            want = prediction["min_relative_change"]
            slack = want * _SLACK
            if prediction["direction"] == "decrease":
                found["holds"] = change <= -want + slack
            else:
                found["holds"] = change >= want - slack
            points[point] = found
    for point in prediction["unchanged"]:
        found = entry(point)
        if found is not None:
            found["holds"] = abs(found["relative_change"]) <= prediction["unchanged_tolerance"] * (1 + _SLACK)
            unchanged[point] = found
    holds = not problems and all(item["holds"] for item in [*points.values(), *unchanged.values()])
    return {"holds": holds, "points": points, "unchanged": unchanged, "problems": problems}


def verdict(
    record: Mapping[str, Any],
    *,
    implemented: Mapping[str, Any],
    contracts_doc: Mapping[str, Any],
    contracts_outcome: Mapping[str, Any],
    summary: Mapping[str, Any],
    amended: Sequence[str],
    analysis: Mapping[str, Any] | None,
    review_round: int = 1,
    reviews: int = 1,
) -> dict[str, Any]:
    """
    Return the verdict of a round.

    Args:
        record (Mapping[str, Any]): The effective record.
        implemented (Mapping[str, Any]): The data of the last `implemented` event, holding `classes`.
        contracts_doc (Mapping[str, Any]): The contracts the last review wrote.
        contracts_outcome (Mapping[str, Any]): What `contracts.check` returned for them, and the `arms` they
            compared with the `rerun.spec` of each of their rows.
        summary (Mapping[str, Any]): The `validate` summary the contracts were checked on.
        amended (Sequence[str]): Fields among `record.PREDICTION_FIELDS` amended after open.
        analysis (Mapping[str, Any] | None): The data of the last `analysed` event, or None.
        review_round (int): The number of the review whose contracts were checked.
        reviews (int): How many reviews the round took in all.

    Returns:
        dict: `verdict` is one of `VERDICTS`, `reasons` say why, and the inputs the person should see are repeated.
    """
    kind = record["kind"]
    for event, data, key in (("implemented", implemented, "classes"), ("contracts", contracts_outcome, "arms")):
        if key not in data:
            raise ProposalError(
                f"The {event} event of this round has no {key!r}, so the ledger was written by an earlier version."
            )
    contracts_ok, gates_ok = bool(contracts_outcome["ok"]), bool(summary["ok"])
    prediction = prediction_outcome(record, summary) if record["prediction"]["points"] else None
    reasons = []
    if not contracts_ok:
        reasons.append("A contract does not hold.")
    if kind == "performance":
        if not gates_ok:
            reasons.append("A validate gate failed.")
        if prediction is None:
            reasons.append("The prediction names no point where it should help.")
        elif not prediction["holds"]:
            reasons.append("The prediction does not hold.")
            reasons.extend(prediction["problems"])
        result = "supported" if not reasons else "not_supported"
    elif kind == "refactor":
        loose = [c["id"] for c in contracts_doc["contracts"] if c["rule"] != "identical"]
        if loose:
            reasons.append(f"A refactor's contracts are all identical, and {loose} are not.")
        result = "supported" if not reasons else "not_supported"
        if result == "supported" and not gates_ok:
            reasons.append("The validate gates did not pass, as they do not for a refactor whose arms are identical.")
    else:
        if contracts_ok:
            reasons.append(f"A {kind} round is judged by a person once its contracts hold.")
        result = "needs_human" if contracts_ok else "not_supported"
    measuring = bool(implemented["classes"]["measuring_stick"])
    if measuring:
        reasons.append("The change touches the measuring stick, so its own numbers cannot judge it.")
        result = "needs_human"
    if amended:
        reasons.append(f"Fields {list(amended)} were amended after the round opened.")
    if reviews > 1:
        reasons.append(f"The round took {reviews} reviews, and these contracts are those of review {review_round}.")
    return {
        "id": record["id"], "kind": kind, "verdict": result, "reasons": reasons, "contracts_ok": contracts_ok,
        "gates_ok": gates_ok, "prediction": prediction, "measuring_stick": measuring, "amended": list(amended),
        "arms": contracts_outcome["arms"],
        "review_round": review_round, "reviews": reviews, "analysis": None if analysis is None else dict(analysis),
    }
