"""The record of a proposal round: what it claims before any code is written, checked and frozen at `open`."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from proposal.contracts import LABELS, MEASURED_FIELDS
from proposal.errors import ProposalError

MODES = ("interactive", "noninteractive")
KINDS = ("performance", "fidelity", "refactor", "tooling")
DIRECTIONS = ("decrease", "increase")
CLAIMS = ("identical", "differs")
GIVEN = (
    "mode", "kind", "workspace", "source", "motivation", "mechanism", "change", "scope", "flag", "default_path",
    "prediction", "refutes_if", "points", "mechanism_signature", "risks", "complexity", "prior", "tests",
)
"""The fields a person writes."""
DEFAULTED = ("base",)
"""Fields a person may give and `open` fills in when they are not, so an opened record always holds them."""
OPTIONAL = ("budget",)
SET_BY_OPEN = ("id", "head_at_open", "created")
FROZEN = ("mode", "kind", "workspace", "source", *SET_BY_OPEN)
"""Fields no amendment may change."""
AGENT_AMENDABLE = ("scope", "risks", "complexity")
"""The only fields a proposal subagent may amend. Every other amendable field is amended by a person."""
PREDICTION_FIELDS = ("change", "prediction", "refutes_if")
"""Fields whose amendment `judge` marks, so a prediction is never fitted to results after the fact."""
MIN_RELATIVE_CHANGE = 0.01
"""The smallest change a prediction may demand, the tolerance of the consumption-set gate in `validate`. A smaller one
is inside the noise the gates themselves allow."""
_PREDICTION_KEYS = {
    "metric", "direction", "min_relative_change", "control", "treatment", "points", "unchanged", "unchanged_tolerance",
}


class RecordError(ProposalError):
    """A record that cannot be opened or amended."""


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))


def _texts(value: Any) -> bool:
    return isinstance(value, list) and all(_text(item) for item in value)


def _source_problems(source: Any, *, opened: bool) -> list[str]:
    if not isinstance(source, dict):
        return ["source is not an object."]
    if "spec" in source and not _text(source["spec"]):
        return ["source.spec is empty."]
    keys = set(source) - {"spec"}
    if keys == {"user"}:
        return [] if _text(source["user"]) else ["source.user is empty."]
    if keys in ({"hypotheses", "node"}, {"hypotheses", "node", "observation"}):
        if "observation" in keys and not opened:
            return ["source.observation is derived by open, not given."]
        if opened and "observation" not in keys:
            return ["An opened hypothesis source records its observation."]
        return [] if all(_text(source[key]) for key in keys) else ["source holds an empty value."]
    return [f"source must be {{user}} or {{hypotheses, node}}, with an optional spec, not {sorted(source)}."]


def _prediction_problems(prediction: Any, points: Sequence[str]) -> list[str]:
    if not isinstance(prediction, dict) or set(prediction) != _PREDICTION_KEYS:
        return [f"prediction must hold exactly {sorted(_PREDICTION_KEYS)}."]
    found = []
    if not _text(prediction["metric"]):
        found.append("prediction.metric is empty.")
    elif prediction["metric"] in LABELS:
        found.append(f"prediction.metric {prediction['metric']!r} names a row and is not measured.")
    elif prediction["metric"] not in MEASURED_FIELDS:
        found.append(f"prediction.metric {prediction['metric']!r} is not a measured field, one of {MEASURED_FIELDS}.")
    if prediction["direction"] not in DIRECTIONS:
        found.append(f"prediction.direction must be one of {DIRECTIONS}.")
    if not _number(prediction["min_relative_change"]) or prediction["min_relative_change"] < MIN_RELATIVE_CHANGE:
        found.append(f"prediction.min_relative_change must be a number of at least {MIN_RELATIVE_CHANGE}.")
    if not _number(prediction["unchanged_tolerance"]) or prediction["unchanged_tolerance"] < 0:
        found.append("prediction.unchanged_tolerance must be a number of at least 0.")
    if not (_text(prediction["control"]) and _text(prediction["treatment"])):
        found.append("prediction.control and prediction.treatment name arms.")
    elif prediction["control"] == prediction["treatment"]:
        found.append("prediction.treatment must be another arm than prediction.control.")
    for key in ("points", "unchanged"):
        if not _texts(prediction[key]):
            found.append(f"prediction.{key} is not a list of point names.")
        else:
            stray = sorted(set(prediction[key]) - set(points))
            if stray:
                found.append(f"prediction.{key} names {stray}, which are not in points.")
    if _texts(prediction["points"]) and _texts(prediction["unchanged"]):
        both = sorted(set(prediction["points"]) & set(prediction["unchanged"]))
        if both:
            found.append(f"prediction names {both} both as changing and as unchanged.")
    return found


def problems(record: Mapping[str, Any], *, opened: bool = False) -> list[str]:
    """
    Return every reason `record` cannot be opened, or, with `opened`, cannot stand as an opened record.

    Args:
        record (Mapping[str, Any]): The record.
        opened (bool): Whether `open` has filled `id`, `head_at_open`, `created` and `base` in.

    Returns:
        list[str]: One sentence per problem, empty when there is none.
    """
    found: list[str] = []
    allowed = {*GIVEN, *DEFAULTED, *OPTIONAL, *SET_BY_OPEN}
    unknown = sorted(set(record) - allowed)
    if unknown:
        found.append(f"Unknown fields {unknown}.")
    required = [*GIVEN, *SET_BY_OPEN, *DEFAULTED] if opened else list(GIVEN)
    missing = [key for key in required if key not in record]
    if missing:
        found.append(f"Missing fields {missing}.")
    if not opened:
        early = [key for key in SET_BY_OPEN if key in record]
        if early:
            found.append(f"Fields {early} are set by open, not given.")
    if missing:
        return found
    if record["mode"] not in MODES:
        found.append(f"mode must be one of {MODES}.")
    if record["kind"] not in KINDS:
        found.append(f"kind must be one of {KINDS}.")
    for key in ("workspace", "motivation", "mechanism", "change", "refutes_if", "complexity"):
        if not _text(record[key]):
            found.append(f"{key} is empty.")
    if "base" in record and not _text(record["base"]):
        found.append("base is empty.")
    found.extend(_source_problems(record["source"], opened=opened))
    if not _texts(record["scope"]) or not record["scope"]:
        found.append("scope is not a non-empty list of path globs.")
    flag = record["flag"]
    if flag is not None:
        if not isinstance(flag, dict) or set(flag) != {"key", "off", "on"} or not _text(flag.get("key")):
            found.append("flag must be null or hold exactly key, off and on.")
        elif flag["off"] == flag["on"]:
            found.append("flag.off and flag.on are equal, so the flag switches nothing.")
    default = record["default_path"]
    if not isinstance(default, dict) or default.get("claim") not in CLAIMS or not _text(default.get("reason")):
        found.append(f"default_path must hold a claim among {CLAIMS} and a reason.")
    points = record["points"]
    if not _texts(points) or not points or len(set(points)) != len(points):
        found.append("points is not a non-empty list of distinct point names.")
        points = []
    found.extend(_prediction_problems(record["prediction"], points))
    signature = record["mechanism_signature"]
    if not isinstance(signature, dict) or not _text(signature.get("text")) or set(signature) - {"text", "windows"}:
        found.append("mechanism_signature must hold a text and optional windows.")
    elif "windows" in signature and not isinstance(signature["windows"], list):
        found.append("mechanism_signature.windows is not a list of pairs.")
    elif any(
        not (isinstance(w, list) and len(w) == 2 and all(_number(t) for t in w) and w[0] < w[1])
        for w in signature.get("windows", [])
    ):
        found.append("mechanism_signature.windows holds pairs [t0, t1] with t0 below t1.")
    if not _texts(record["risks"]):
        found.append("risks is not a list of sentences.")
    prior = record["prior"]
    if prior is not None and not (isinstance(prior, dict) and set(prior) == {"id", "differs"}
                                  and _text(prior["id"]) and _text(prior["differs"])):
        found.append("prior must be null or hold an id and how this round differs.")
    if not _texts(record["tests"]) or not record["tests"]:
        found.append("tests is not a non-empty list of pytest arguments.")
    budget = record.get("budget")
    if record["mode"] == "noninteractive":
        if not (isinstance(budget, dict) and set(budget) == {"dev_runs", "wall_hours"}
                and isinstance(budget["dev_runs"], int) and not isinstance(budget["dev_runs"], bool)
                and budget["dev_runs"] >= 0 and _number(budget["wall_hours"]) and budget["wall_hours"] > 0):
            found.append("A noninteractive record needs a budget of dev_runs and wall_hours.")
    elif "budget" in record:
        found.append("An interactive record has no budget.")
    return found


def canonical(record: Mapping[str, Any]) -> str:
    """Return the text the sha of `record` is taken over: sorted keys, no spaces."""
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256(record: Mapping[str, Any]) -> str:
    """Return the sha256 of `canonical(record)`."""
    return hashlib.sha256(canonical(record).encode()).hexdigest()


def effective(record: Mapping[str, Any], amendments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return `record` with every amendment's `field` set to its `value`, in order. `record` is not changed."""
    out = json.loads(json.dumps(record))
    for amendment in amendments:
        out[amendment["field"]] = amendment["value"]
    return out


def amend_problem(record: Mapping[str, Any], field: str, value: Any, by: str) -> str | None:
    """
    Return why `field` of the opened `record` may not become `value` when amended by `by`, or None.

    Args:
        record (Mapping[str, Any]): The effective opened record.
        field (str): The field to amend.
        value (Any): Its new value.
        by (str): `person` or `agent`.

    Returns:
        str | None: The reason, or None when the amendment may be appended.
    """
    if by not in ("person", "agent"):
        return f"An amendment is by a person or an agent, not {by!r}."
    if field in FROZEN:
        return f"{field} is frozen at open and is never amended."
    if field not in (*GIVEN, *DEFAULTED, *OPTIONAL):
        return f"{field} is not a field of the record."
    if by == "agent" and field not in AGENT_AMENDABLE:
        return f"An agent may amend only {AGENT_AMENDABLE}, not {field}."
    found = problems(effective(record, [{"field": field, "value": value}]), opened=True)
    return " ".join(found) if found else None
