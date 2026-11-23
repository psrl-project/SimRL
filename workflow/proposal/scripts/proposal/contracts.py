"""Contracts: what the reviewer says must hold between two sides of a round, written before anything runs, and
judged only from the rows `validate` produced. The reviewer states rules and never a conclusion."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from proposal.errors import ProposalError

RULES = ("identical", "differs", "within")
CONTRACT_KINDS = ("default_path", "wired", "other")
_KEYS = {"id", "kind", "surface", "reason", "rule", "fields", "points", "sides"}
_BEHAVIOUR_KINDS = ("performance", "fidelity")
"""Kinds whose change must be shown to alter the run."""
_GATES = ("same_code", "same_driver")
MEASURED_FIELDS = (
    "span", "versions_done", "consumed_groups", "tokens_per_group", "consumed_tokens", "mean_concurrency",
    "peak_concurrency", "preemptions", "dropped", "livelocked",
)
"""The row fields a contract may compare: `gates.MEASURED_KEYS`, `srl.simulator.measure.GATED_KEYS` and the
`livelocked` flag `collect.measure` adds. They are written out here because this module imports neither the validate
scripts nor `srl`, and a test pins the set."""
LABELS = ("point", "arm", "row_id", "speedup", "rerun", "code")
"""Row fields that name or derive from a row and are never measured, so comparing them proves nothing."""


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _contract_problems(contract: Any, points: set[str]) -> list[str]:
    if not isinstance(contract, dict):
        return ["A contract is not an object."]
    name = contract.get("id", "?")
    keys = set(contract)
    expected = _KEYS | ({"tolerance"} if contract.get("rule") == "within" else set())
    if keys != expected:
        return [f"Contract {name} must hold exactly {sorted(expected)}, the tolerance only for the within rule."]
    found = []
    for key in ("id", "surface", "reason"):
        if not _text(contract[key]):
            found.append(f"Contract {name} has an empty {key}.")
    if contract["kind"] not in CONTRACT_KINDS:
        found.append(f"Contract {name} has the kind {contract['kind']!r}, not one of {CONTRACT_KINDS}.")
    if contract["rule"] not in RULES:
        found.append(f"Contract {name} has the rule {contract['rule']!r}, not one of {RULES}.")
    tolerance = contract.get("tolerance")
    if contract["rule"] == "within" and (
        isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or tolerance < 0
    ):
        found.append(f"Contract {name} needs a tolerance of at least 0.")
    if not (isinstance(contract["fields"], list) and contract["fields"] and all(map(_text, contract["fields"]))):
        found.append(f"Contract {name} compares no fields.")
    else:
        labels = [f for f in contract["fields"] if f in LABELS]
        unknown = [f for f in contract["fields"] if f not in LABELS and f not in MEASURED_FIELDS]
        if labels:
            found.append(f"Contract {name} compares {labels}, which name a row and are not measured.")
        if unknown:
            found.append(f"Contract {name} compares {unknown}, which are not among the measured {MEASURED_FIELDS}.")
    if not (isinstance(contract["points"], list) and contract["points"] and all(map(_text, contract["points"]))):
        found.append(f"Contract {name} names no points.")
    else:
        stray = sorted(set(contract["points"]) - points)
        if stray:
            found.append(f"Contract {name} names {stray}, which are not in the record's points.")
    sides = contract["sides"]
    if not (
        isinstance(sides, list)
        and len(sides) == 2
        and all(
            isinstance(s, dict) and set(s) == {"arm", "workspace"} and _text(s["arm"]) and _text(s["workspace"])
            for s in sides
        )
    ):
        found.append(f"Contract {name} needs two sides, each an arm and a workspace.")
    elif sides[0]["arm"] == sides[1]["arm"]:
        found.append(f"Contract {name} compares the arm {sides[0]['arm']!r} with itself.")
    return found


def _sides(contract: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return the well-formed sides of `contract`, none when it has no usable `sides`."""
    sides = contract.get("sides")
    return [s for s in sides if isinstance(s, Mapping) and "workspace" in s] if isinstance(sides, list) else []


def problems(document: Any, record: Mapping[str, Any]) -> list[str]:
    """
    Return every reason `document` is not a usable set of contracts for `record`.

    Args:
        document (Any): The parsed `contracts.json`, `{"contracts": [...]}`.
        record (Mapping[str, Any]): The effective record of the round.

    Returns:
        list[str]: One sentence per problem, empty when there is none.
    """
    if not isinstance(document, dict) or set(document) != {"contracts"} or not isinstance(document["contracts"], list):
        return ["A contracts document is an object holding only a list of contracts."]
    items = document["contracts"]
    if not items:
        return ["A contracts document holds at least one contract."]
    points = set(record["points"])
    own = record["workspace"]
    if not any(side["workspace"] == own for c in items if isinstance(c, dict) for side in _sides(c)):
        return [f"No contract compares a side that runs in {own}, the round's own workspace."]
    found = [problem for contract in items for problem in _contract_problems(contract, points)]
    if found:
        return found
    ids = [contract["id"] for contract in items]
    if len(set(ids)) != len(ids):
        found.append(f"Contract ids repeat: {ids}.")
    kinds = {contract["kind"] for contract in items}
    if record["flag"] is not None and "default_path" not in kinds:
        found.append("A round with a flag needs a default_path contract about the flag off.")
    if record["kind"] in _BEHAVIOUR_KINDS and not any(
        contract["kind"] == "wired" and contract["rule"] == "differs" for contract in items
    ):
        found.append(f"A {record['kind']} round needs a wired contract whose rule is differs.")
    if record["kind"] == "refactor":
        loose = [contract["id"] for contract in items if contract["rule"] != "identical"]
        if loose:
            found.append(f"Every contract of a refactor is identical, but {loose} are not.")
    return found


def _unusable(value: Any) -> bool:
    """Whether `value` is a float that is NaN or infinite, which no rule can compare."""
    return isinstance(value, float) and not math.isfinite(value)


def _holds(rule: str, tolerance: float, left: Any, right: Any) -> bool:
    if rule == "identical":
        return left == right
    if rule == "differs":
        return left != right
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (left, right)):
        return False
    scale = max(abs(left), abs(right))
    return scale == 0 or abs(left - right) <= tolerance * scale


def _require_summary_shape(summary: Any) -> None:
    """Raise `ProposalError` when `summary` lacks what `check` reads from it."""
    if not isinstance(summary, Mapping):
        raise ProposalError("A summary is an object.")
    gates = summary.get("gates")
    if not isinstance(gates, Mapping):
        raise ProposalError("A summary holds its gates as an object.")
    for gate in _GATES:
        if not isinstance(gates.get(gate), Mapping) or "ok" not in gates[gate]:
            raise ProposalError(f"A summary holds the {gate} gate with an ok.")
    if not isinstance(summary.get("workspaces"), Mapping):
        raise ProposalError("A summary holds its workspaces as an object.")
    rows = summary.get("rows")
    if not isinstance(rows, list) or not all(isinstance(row, Mapping) and "row_id" in row for row in rows):
        raise ProposalError("A summary holds its rows as a list of objects, each with a row_id.")


def check(document: Mapping[str, Any], summary: Mapping[str, Any]) -> dict[str, Any]:
    """
    Judge every contract from the rows of a `validate` summary.

    A contract holds when its rule holds at every one of its points: `identical` when every field is equal,
    `differs` when at least one field differs, `within` when every field differs by at most `tolerance` relative to
    the larger value. A `within` comparison of a field that is not a number does not hold. A field that either row of
    a point lacks, or holds as NaN or infinity, is a problem and the contract does not hold there, whatever its rule,
    so a misspelled or never measured field cannot make a contract hold vacuously.

    Args:
        document (Mapping[str, Any]): Contracts that passed `problems`.
        summary (Mapping[str, Any]): A `summary.json` written by `gates.summary_document`.

    Returns:
        dict: `ok` only when the set-level gates passed, every side ran in its declared workspace, every row is
            present and every contract holds. `problems` and per-contract `results` say why not.

    Raises:
        ProposalError: When `summary` lacks the gates, workspaces or rows this reads.
    """
    _require_summary_shape(summary)
    found: list[str] = []
    for gate in _GATES:
        if not summary["gates"][gate]["ok"]:
            found.append(f"The {gate} gate failed, so no row of this summary can be compared.")
    rows = {row["row_id"]: row for row in summary["rows"]}
    results = []
    for contract in document["contracts"]:
        for side in contract["sides"]:
            ran = (summary["workspaces"].get(side["arm"]) or {}).get("name")
            if ran != side["workspace"]:
                found.append(
                    f"Contract {contract['id']} needs {side['arm']} from {side['workspace']}, it ran in {ran}."
                )
        verdicts = {}
        for point in contract["points"]:
            ids = [f"{point}/{side['arm']}" for side in contract["sides"]]
            missing = [row_id for row_id in ids if row_id not in rows]
            if missing:
                found.append(f"Contract {contract['id']} needs rows {missing}, which the summary does not hold.")
                verdicts[point] = "missing"
                continue
            left, right = rows[ids[0]], rows[ids[1]]
            absent = [
                f"{f} is missing or not finite in "
                f"{', '.join(row_id for row_id, row in zip(ids, (left, right)) if f not in row or _unusable(row[f]))}"
                for f in contract["fields"]
                if f not in left or f not in right or _unusable(left[f]) or _unusable(right[f])
            ]
            if absent:
                lacks = "; ".join(absent)
                found.append(f"Contract {contract['id']} at {point} compares a field a row lacks: {lacks}.")
                verdicts[point] = "fails"
                continue
            per_field = [
                _holds(contract["rule"], contract.get("tolerance", 0.0), left.get(f), right.get(f))
                for f in contract["fields"]
            ]
            ok = any(per_field) if contract["rule"] == "differs" else all(per_field)
            verdicts[point] = "holds" if ok else "fails"
        results.append(
            {"id": contract["id"], "holds": all(v == "holds" for v in verdicts.values()), "points": verdicts}
        )
    return {"ok": not found and all(r["holds"] for r in results), "problems": found, "results": results}
