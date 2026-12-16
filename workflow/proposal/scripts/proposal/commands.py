"""The command line of proposal rounds. Every command reads and writes the ledger through `ledger`, and only these
commands write it.

Exit codes: 0 success, 1 a check that ran and did not pass or a refusal of the workspace command, 2 an input or state
error.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tier_check
from proposal import closing, codereview, contracts, guard, judge, ledger, record, runner, scope, suite
from proposal.errors import ProposalError

ROOT = runner.ROOT
_HYPOTHESES = ROOT / "workflow" / "analysis" / "scripts" / "hypotheses.py"
ALWAYS_ALLOWED = ("tests", "docs")
"""Path classes a change may touch whatever the record's `scope` says, since new behaviour needs a test."""
SUMMARY_KEYS = ("rows", "summary", "gates", "workspaces", "ok", "control_failures")
NEXT = {
    "opened": "implement the change and commit it, then run check",
    "revising": "fix what the review or the contracts found and commit it, then run check",
    "implemented": "dispatch proposal-reviewer, then run reviewed, or run check again if the workspace moved since",
    "reviewed": "dispatch validate with the contracts and the record's points, then run validated, or, if the "
                "workspace moved to a new head since, run check again, which sends the change back to review",
    "validated": "run validated again, since the contracts were not recorded",
    "contracts": "run judge",
    "judged": "show the verdict to the person, who stops here or runs analysis and then analysed",
    "analysed": "run judge again, then ask the person how to close",
    "closed": "nothing, the round is closed",
}


def _hypotheses():
    name = "proposal_hypotheses"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _HYPOTHESES)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _load_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ProposalError(f"{path} cannot be read as JSON: {error}") from error


def _read_bytes(path: Path) -> bytes:
    try:
        return Path(path).read_bytes()
    except OSError as error:
        raise ProposalError(f"{path} cannot be read: {error}") from error


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _amendments(events: Sequence[dict]) -> list[dict]:
    return [event["data"] for event in events if event["kind"] == "amend"]


def round_state(root: Path, round_id: str) -> tuple[Path, str, int, list[dict], dict]:
    """
    Return the ledger directory, the workspace, the number, the events and the effective record of `round_id`.

    Raises:
        ProposalError: When the round has no events or its chain is broken.
    """
    workspace, n = ledger.parse_id(round_id)
    directory = ledger.round_dir(runner.main_checkout(root), workspace, n)
    events = ledger.read(directory)
    if not events:
        raise ProposalError(f"There is no round {round_id} in {directory.parent}.")
    broken = ledger.verify(directory)
    if broken:
        raise ProposalError(f"The ledger of {round_id} is not intact: {broken}")
    base = _load_json(directory / ledger.RECORD)
    return directory, workspace, n, events, record.effective(base, _amendments(events))


def _require(events: Sequence[dict], allowed: Sequence[str], command: str) -> str:
    current = ledger.state(events)
    if current not in allowed:
        raise ProposalError(f"{command} needs the round to be {' or '.join(allowed)}, and it is {current}.")
    return current


def tree_of(root: Path, workspace: str) -> Path:
    """Return the directory of the active dev workspace `workspace`."""
    row = runner.dev_row(root, workspace)
    if row["status"] != "active":
        raise ProposalError(f"The workspace {workspace} is {row['status']}, not active.")
    return Path(row["path"])


def _require_reviewed_tree(root: Path, workspace: str, events: Sequence[dict]) -> None:
    """
    Raise unless the workspace stands exactly where the last passing `check` left it.

    Raises:
        ProposalError: When the workspace is gone, its head is not the last `implemented` head, or it holds
            uncommitted changes.
    """
    tree = tree_of(root, workspace)
    if not tree.is_dir():
        raise ProposalError(f"The directory of the workspace {workspace} is missing, so its tree cannot be checked.")
    wanted = ledger.last(events, "implemented")["data"]["head"]
    head = runner.git(tree, "rev-parse", "HEAD")
    if head != wanted:
        raise ProposalError(
            f"The head of {workspace} is {head[:12]} and the last check passed {wanted[:12]}. Run check again."
        )
    if runner.git(tree, "status", "--porcelain"):
        raise ProposalError(f"The workspace {workspace} holds uncommitted changes since the last check.")


def _reviewed_contracts(directory: Path, events: Sequence[dict]) -> tuple[int, dict]:
    """
    Return the number of the last review and its contracts, after checking both of its files against the ledger.

    Raises:
        ProposalError: When `review.json` or `contracts.json` no longer matches the sha `reviewed` recorded.
    """
    data = ledger.last(events, "reviewed")["data"]
    number = data["round"]
    contents = {}
    for name, key in (("review.json", "review_sha256"), ("contracts.json", "contracts_sha256")):
        raw = _read_bytes(directory / "review" / str(number) / name)
        if _sha256(raw) != data[key]:
            raise ProposalError(f"review/{number}/{name} no longer matches the sha recorded when it was reviewed.")
        contents[name] = raw
    try:
        return number, json.loads(contents["contracts.json"])
    except json.JSONDecodeError as error:
        raise ProposalError(f"review/{number}/contracts.json cannot be read as JSON: {error}") from error


def _compared_arms(document: Mapping[str, Any], rec: Mapping[str, Any], summary: Mapping[str, Any]) -> dict[str, Any]:
    """
    Return, for every arm the contracts and the prediction compare, the workspace it ran in and the `rerun.spec` of
    each of its rows, so the person sees how each arm was configured.
    """
    names = {side["arm"] for contract in document["contracts"] for side in contract["sides"]}
    names |= {rec["prediction"]["control"], rec["prediction"]["treatment"]}
    arms: dict[str, Any] = {}
    for arm in sorted(names):
        ran = (summary["workspaces"].get(arm) or {}).get("name")
        rows = [row for row in summary["rows"] if row.get("arm") == arm]
        specs = {str(row["row_id"]): (row.get("rerun") or {}).get("spec") for row in rows}
        arms[arm] = {"workspace": ran, "specs": specs}
    return arms


def _ran_in(summary: Mapping[str, Any], arm: str) -> str | None:
    """Return the workspace the summary says `arm` ran in, or None when it declares none."""
    side = summary["workspaces"].get(arm)
    return side.get("name") if isinstance(side, Mapping) else None


def _own_arms(summary: Mapping[str, Any], rec: Mapping[str, Any], document: Mapping[str, Any]) -> set[str]:
    """
    Return the arms whose rows must be measured on this round's tree, and refuse a prediction pinned elsewhere.

    The set comes from the record and the contracts first, and from the summary only as an addition, since the summary
    is the side that is checked. When the prediction names points, which `judge` then reports, its treatment must be
    declared in the round's own workspace and its control in the record's `base`, because the judged change is the one
    between them.

    Raises:
        ProposalError: When the prediction's arms are not declared where the record puts them.
    """
    workspace = rec["workspace"]
    arms = {side["arm"] for c in document["contracts"] for side in c["sides"] if side["workspace"] == workspace}
    if rec["prediction"]["points"]:
        prediction = rec["prediction"]
        where = {"treatment": workspace, "control": rec["base"]}
        for role, wanted in where.items():
            arm = prediction[role]
            if _ran_in(summary, arm) != wanted:
                raise ProposalError(
                    f"The prediction's {role} arm {arm!r} must run in {wanted}, and the summary says "
                    f"{_ran_in(summary, arm)!r}, so the judged change would not be this round's."
                )
        # Restates the invariant the `_ran_in` check above enforces, so the treatment is fingerprinted even if the
        # summary stopped declaring it. It is not dead code: keep it.
        arms.add(prediction["treatment"])
    arms |= {arm for arm in summary["workspaces"] if _ran_in(summary, arm) == workspace}
    return arms


def _stray_fingerprints(summary: Mapping[str, Any], arms: set[str], fingerprint: str) -> list[str]:
    """Return the ids of the rows of `arms` that were not measured on `fingerprint`."""
    return sorted(
        str(row["row_id"]) for row in summary["rows"]
        if row.get("arm") in arms and (row.get("code") or {}).get("fingerprint") != fingerprint
    )


def _confirmed_observation(path: Path, node_id: str) -> str:
    tree = _hypotheses()
    nodes = tree.load(Path(path))
    node = next((item for item in nodes if item.id == node_id), None)
    if not isinstance(node, tree.Hypothesis):
        raise ProposalError(f"{path} has no hypothesis {node_id}.")
    if node.status != "confirmed" or (node.confidence or 0.0) < tree.THRESHOLD:
        raise ProposalError(
            f"Hypothesis {node_id} is {node.status} at confidence {node.confidence}, and a round starts only from "
            f"one confirmed at {tree.THRESHOLD} or more."
        )
    return tree.root_observation(nodes, node_id)


def _expect_text(signature: dict) -> str:
    lines = [signature["text"]]
    lines.extend(f"window {t0} {t1}" for t0, t1 in signature.get("windows", []))
    return "\n".join(lines) + "\n"


def _unclosed_noninteractive(main: Path) -> list[tuple[str, str, str]]:
    """
    Return the non-interactive rounds in `main` that hold the one slot, as `(id, kind, why)`.

    The rounds themselves are read, never the implementing pointer, which is only an index. Whether a round is closed
    is asked of its events alone, so a closed round never holds the slot, whatever its sidecar says, since a damaged
    historical round is for `ls` and `check` to report. A round that is not closed holds it, and `kind` says how to
    free it: `open` (readable, close it), `lost` (its sidecar is lost), `disagrees` (its sidecar disagrees with its
    events) or `unrepairable` (its events, chain or record cannot be trusted or read). A record that is not the one the
    round opened with counts as `unrepairable`, so editing `mode` does not free the slot.
    """
    found: list[tuple[str, str, str]] = []
    for workspace, n in ledger.all_rounds(main):
        round_id = f"{workspace}/{n}"
        directory = ledger.round_dir(main, workspace, n)
        try:
            events = ledger.read(directory)
            if not events:
                found.append((round_id, "unrepairable", "it has no events"))
                continue
            if ledger.state(events) == "closed":
                continue
            given = _load_json(directory / ledger.RECORD)
            mode = given["mode"]
            kind, problems = ledger.damage(directory)
            if mode == "interactive":
                if kind == "chain":
                    why = f"its ledger is not intact, so its mode cannot be trusted: {problems}"
                elif events[0]["data"]["record_sha256"] == record.sha256(given):
                    continue
                else:
                    why = "its record is not the one it was opened with"
                found.append((round_id, "unrepairable", why))
                continue
        except (ProposalError, OSError, KeyError, TypeError) as error:
            why = str(error) if isinstance(error, ProposalError) else f"it cannot be read: {error!r}"
            found.append((round_id, "unrepairable", why))
            continue
        if mode != "noninteractive":
            found.append((round_id, "unrepairable", f"its record has the mode {mode!r}"))
        elif kind == "intact":
            found.append((round_id, "open", f"it is {ledger.state(events)}"))
        elif kind == "sidecar_lost":
            found.append((round_id, "lost", f"its ledger is not intact: {problems}"))
        elif kind == "sidecar_disagrees":
            found.append((round_id, "disagrees", f"its ledger is not intact: {problems}"))
        else:
            found.append((round_id, "unrepairable", f"its ledger is not intact: {problems}"))
    return found


_CLOSE = "`proposal close {id} --as kept|discarded`"
_SLOT_TEXT = {
    "open": "{why}. Close it with " + _CLOSE + ".",
    "lost": "{why}. Its sidecar is lost, so run `proposal reseal {id}` and then " + _CLOSE + ".",
    "disagrees": (
        "{why}. Its sidecar disagrees with its events or cannot be read, which may report removed events, so show it "
        "to a person. If the person accepts the shorter ledger, delete the sidecar, run `proposal reseal {id}` "
        "and then " + _CLOSE + "."
    ),
    "unrepairable": (
        "{why}. No command repairs this. A person must restore the damaged file or move the round's directory aside."
    ),
}


def _slot_refusal(unclosed: Sequence[tuple[str, str, str]]) -> str:
    """Return the refusal naming each round that holds the one non-interactive slot, what is wrong, and the exit."""
    lines = ["Only one non-interactive round may be open at a time, and these are not closed:"]
    for round_id, kind, why in unclosed:
        lines.append(f"  {round_id}: " + _SLOT_TEXT[kind].format(id=round_id, why=why))
    return "\n".join(lines)


def cmd_open(root: Path, record_path: Path) -> str:
    """Check the record, take the test baseline in the workspace, freeze the record, and return the new round's id."""
    given = _load_json(record_path)
    found = record.problems(given) if isinstance(given, dict) else ["A record is a JSON object."]
    if found:
        raise ProposalError("The record cannot be opened. " + " ".join(found))
    main = runner.main_checkout(root)
    workspace = given["workspace"]
    tree = tree_of(root, workspace)
    still = ledger.open_round(main, workspace)
    if still is not None:
        raise ProposalError(f"Round {workspace}/{still} is not closed, so no new round opens in {workspace}.")
    if runner.git(tree, "status", "--porcelain"):
        raise ProposalError(
            f"The workspace {workspace} holds uncommitted changes, so its head is not where the round starts."
        )
    source = dict(given["source"])
    if "hypotheses" in source:
        source["observation"] = _confirmed_observation(Path(source["hypotheses"]), source["node"])
    if given["mode"] == "noninteractive":
        busy = _unclosed_noninteractive(main)
        if busy:
            raise ProposalError(_slot_refusal(busy))
    n = max(ledger.rounds(main, workspace), default=0) + 1
    filled = {
        **given,
        "id": f"{workspace}/{n}",
        "head_at_open": runner.git(tree, "rev-parse", "HEAD"),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base": given.get("base", runner.dev_row(root, workspace)["parent"]),
        "source": source,
    }
    found = record.problems(filled, opened=True)
    if found:
        raise ProposalError("The filled record is not valid. " + " ".join(found))
    baseline = suite.failing(root, workspace, filled["tests"])
    directory = ledger.round_dir(main, workspace, n)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ledger.RECORD).write_text(json.dumps(filled, indent=1, sort_keys=True) + "\n")
    (directory / "expect.txt").write_text(_expect_text(filled["mechanism_signature"]))
    (directory / "tests_at_open.json").write_text(json.dumps(sorted(baseline), indent=1) + "\n")
    ledger.begin(directory)
    if filled["mode"] == "noninteractive":
        ledger.write_pointer(main, filled["id"], workspace, tree)
    ledger.append(directory, "opened", {"record_sha256": record.sha256(filled), "failing_at_open": len(baseline)})
    return filled["id"]


def cmd_guard(root: Path, stdin_text: str) -> tuple[int, str]:
    """
    Decide one `PreToolUse` call on an edit tool.

    Returns:
        tuple[int, str]: 0 and an empty string to allow, 2 and the reason to refuse. Every failure refuses, because a
            guard that cannot decide must not permit.
    """
    try:
        found = guard.payload(stdin_text)
        reasons = guard.decide_write(root, runner.main_checkout(root), guard.target(found))
    except Exception as error:
        return 2, f"proposal guard refuses because it could not decide: {type(error).__name__}: {error}"
    return (0, "") if not reasons else (2, "\n".join(reasons))


def cmd_guard_bash(root: Path, stdin_text: str) -> tuple[int, str]:
    """
    Decide one `PreToolUse` call on the Bash tool.

    Returns:
        tuple[int, str]: 0 and an empty string to allow, 2 and the reason to refuse. Every failure refuses, because a
            guard that cannot decide must not permit.
    """
    try:
        found = guard.payload(stdin_text)
        reasons = guard.decide_bash(runner.main_checkout(root), (found.get("tool_input") or {}).get("command"))
    except Exception as error:
        return 2, f"proposal guard-bash refuses because it could not decide: {type(error).__name__}: {error}"
    return (0, "") if not reasons else (2, "\n".join(reasons))


def cmd_check(root: Path, round_id: str, *, dry_run: bool) -> dict[str, Any]:
    """Check what the round changed. On a pass, unless `dry_run`, append `implemented`."""
    directory, workspace, _, events, rec = round_state(root, round_id)
    current = _require(events, ("opened", "revising", "implemented", "reviewed"), "check")
    tree = tree_of(root, workspace)
    base = rec["head_at_open"]
    problems = []
    if runner.git(tree, "status", "--porcelain"):
        problems.append("The workspace holds uncommitted changes.")
    if not runner.is_ancestor(tree, base, "HEAD"):
        problems.append(f"The head no longer descends from {base[:12]}, where the round opened.")
    head = runner.git(tree, "rev-parse", "HEAD")
    if current in ("revising", "reviewed"):
        last = ledger.last(events, "implemented")["data"]["head"]
        why = "answer the review" if current == "revising" else "justify a new review"
        if head == last:
            problems.append(f"The head is where the last check passed, so nothing was changed to {why}.")
        elif not runner.git(tree, "diff", "--name-only", f"{last}..HEAD"):
            problems.append(f"The commits since the last check change no file, so nothing was changed to {why}.")
    paths = runner.changed_paths(tree, base)
    if not paths:
        problems.append("Nothing was committed since the round opened.")
    merges = runner.git(tree, "rev-list", "--merges", f"{base}..HEAD").split()
    if merges:
        problems.append(f"Merge commits came in after the round opened: {merges}.")
    report = scope.report(paths, scope.load_classes())
    problems.extend(report["problems"])
    strays = [
        path for path, name in report["paths"].items()
        if name not in ALWAYS_ALLOWED and not tier_check.matches(path, rec["scope"])
    ]
    if strays:
        problems.append(f"Paths changed outside the record's scope {rec['scope']}: {strays}.")
    baseline = _load_json(directory / "tests_at_open.json")
    new = suite.new_failures(root, workspace, rec["tests"], baseline)
    if new:
        problems.append(f"Tests fail now that passed when the round opened: {new}.")
    result = {"ok": not problems, "problems": problems, "scope": report, "new_failures": new, "head": head}
    if result["ok"] and not dry_run:
        ledger.append(directory, "implemented", {
            "head": head, "fingerprint": runner.fingerprint(tree), "classes": report,
        })
    return result


def _period_start(events: Sequence[Mapping[str, Any]]) -> float:
    """
    Return when the round entered the implementing state it is in now, as a POSIX timestamp.

    The wall budget pays for the agent's working time, not for the person's, so a `revising` round is measured from
    the verdict or the contract check that sent it back rather than from `open`.
    """
    if ledger.state(events) != "revising":
        return ledger.opened_at(events)
    back = [event for event in events if event["kind"] in ("reviewed", "contracts")]
    if not back:
        return ledger.opened_at(events)
    return datetime.fromisoformat(back[-1]["at"]).timestamp()


def _budget_problem(rec: Mapping[str, Any], events: Sequence[Mapping[str, Any]]) -> str | None:
    """Return why the budget forbids another dev run, or None. A run already under way is never stopped."""
    budget = rec.get("budget")
    if budget is None:
        return "A round with no budget takes no dev runs, which only a non-interactive round does."
    done = sum(1 for event in events if event["kind"] == "dev_run")
    if done >= budget["dev_runs"]:
        return f"The budget allows {budget['dev_runs']} dev runs and {done} were taken."
    spent = (time.time() - _period_start(events)) / 3600.0
    if spent > budget["wall_hours"]:
        return f"The budget allows {budget['wall_hours']} wall hours and {spent:.2f} have passed."
    return None


def _summaries(stdout: str) -> list[dict[str, Any]]:
    """
    Return the top-level JSON objects of `stdout` that start in the first column of a line, in print order.

    An object that lies inside an earlier parsed one is part of it and is skipped, so an `indent=0` summary does
    not offer its own nested objects. Text that does not parse, however deeply nested or large, is skipped.
    """
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    end = 0
    for match in re.finditer(r"^\{", stdout, re.MULTILINE):
        if match.start() < end:
            continue
        try:
            value, end = decoder.raw_decode(stdout, match.start())
        except (ValueError, RecursionError):
            continue
        found.append(value)
    return found


def _span_of(value: Any) -> tuple[float | None, str | None]:
    """Return `value` as a span, or why it is no measurement."""
    if not isinstance(value, bool) and isinstance(value, (int, float)):
        try:
            span = float(value)
        except OverflowError:
            span = math.inf
        if math.isfinite(span) and span >= 0:
            return span, None
    return None, f"The span {value!r:.80} is not a finite non-negative number, so it is no measurement."


def _measured(stdout: str) -> tuple[dict[str, Any], float | None, str | None]:
    """
    Return the values a dev run printed, its span, and why there is no span, if there is none.

    Everything comes from the last top-level JSON object of `stdout`, however it is indented and whatever text
    follows it, because a reported number must come from the object the driver ended with. When that object holds no
    `span`, or one that is not a finite non-negative number, there is no span. Output with no such object gives no
    values and no span.
    """
    found = _summaries(stdout)
    if not found:
        return {}, None, None
    last = found[-1]
    if "span" not in last:
        return last, None, "The last JSON object the driver printed carried no span."
    return (last, *_span_of(last["span"]))


def _driver_inside(tree: Path, script: str) -> bool:
    """Return whether `script` names an existing file that lies inside the workspace `tree` itself."""
    path = Path(script)
    if path.is_absolute() or ".." in path.parts or not (tree / path).is_file():
        return False
    return (tree / path).resolve().is_relative_to(tree.resolve())


def cmd_dev(root: Path, round_id: str, point_path: Path, script: str) -> dict[str, Any]:
    """
    Run one point of the round through the workspace runner, and record what it measured.

    The run counts against the budget whatever it returns, because it consumed the budget. Only a refusal that never
    started a run appends nothing.

    Args:
        root (Path): Any checkout of the repository.
        round_id (str): The round, as `<workspace>/<n>`.
        point_path (Path): A JSON file holding the spec of one point as an object.
        script (str): The driver, a path inside the workspace, since that is the code the run uses.

    Returns:
        dict[str, Any]: The number of this dev run, its spec, the values it printed, its span and its return code.

    Raises:
        ProposalError: When the state, the budget, the point or the script forbids the run, or another dev run of
            this round is under way.
    """
    directory = round_state(root, round_id)[0]
    with ledger.dev_exclusive(directory):
        return _dev_locked(root, round_id, point_path, script)


def _dev_locked(root: Path, round_id: str, point_path: Path, script: str) -> dict[str, Any]:
    """Run `cmd_dev` while the caller holds the dev lock, reading the round afresh so the count is current."""
    directory, workspace, _, events, rec = round_state(root, round_id)
    _require(events, ledger.IMPLEMENTING, "dev")
    problem = _budget_problem(rec, events)
    if problem is not None:
        raise ProposalError(problem)
    tree = tree_of(root, workspace)
    if not _driver_inside(tree, script):
        raise ProposalError(f"The script {script!r} must be a path inside {workspace} that exists.")
    spec = _load_json(point_path)
    if not isinstance(spec, dict):
        raise ProposalError(f"{point_path} must hold a JSON object describing one point.")
    n = sum(1 for event in events if event["kind"] == "dev_run") + 1
    target = directory / "dev"
    target.mkdir(parents=True, exist_ok=True)
    point_file = target / f"{n}.point.json"
    point_file.write_text(json.dumps(spec, indent=1, sort_keys=True) + "\n")
    done = runner.workspace(
        root, "run", workspace, "--", sys.executable, script, "--point", str(point_file.resolve()), check=False
    )
    gated, span, span_problem = _measured(done.stdout)
    # The budget is charged first, so a failure to write the artifact leaves the run counted.
    ledger.append(directory, "dev_run", {
        "n": n, "spec_sha256": _sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()),
        "script": script, "returncode": done.returncode, "span": span, "gated": gated,
    })
    (target / f"{n}.json").write_text(
        json.dumps({"n": n, "spec": spec, "script": script, "returncode": done.returncode, "gated": gated,
                    "span": span, "span_problem": span_problem, "stdout_tail": done.stdout[-2000:],
                    "stderr_tail": done.stderr[-2000:]},
                   indent=1, sort_keys=True) + "\n"
    )
    return {"n": n, "spec": spec, "gated": gated, "span": span, "returncode": done.returncode}


def cmd_reviewed(root: Path, round_id: str, source: Path) -> str:
    """Take the reviewer's `review.json` and `contracts.json` into the ledger, and return the review's verdict."""
    directory, workspace, _, events, rec = round_state(root, round_id)
    _require(events, ("implemented",), "reviewed")
    _require_reviewed_tree(root, workspace, events)
    raws = {name: _read_bytes(Path(source) / name) for name in ("review.json", "contracts.json")}
    try:
        review, document = (json.loads(raws[name]) for name in ("review.json", "contracts.json"))
    except json.JSONDecodeError as error:
        raise ProposalError(f"The reviewer's files cannot be read as JSON: {error}") from error
    found = codereview.problems(review) + contracts.problems(document, rec)
    if found:
        raise ProposalError("The review cannot be taken. " + " ".join(found))
    number = sum(1 for event in events if event["kind"] == "reviewed") + 1
    target = directory / "review" / str(number)
    target.mkdir(parents=True, exist_ok=True)
    for name, raw in raws.items():
        (target / name).write_bytes(raw)
    ledger.append(directory, "reviewed", {
        "round": number, "verdict": review["verdict"],
        "review_sha256": _sha256(raws["review.json"]), "contracts_sha256": _sha256(raws["contracts.json"]),
    })
    return review["verdict"]


def cmd_validated(root: Path, round_id: str, summary_path: Path) -> dict[str, Any]:
    """Record a validate summary and recompute the last review's contracts from it."""
    directory, workspace, _, events, rec = round_state(root, round_id)
    _require(events, ("reviewed", "validated"), "validated")
    _require_reviewed_tree(root, workspace, events)
    raw = _read_bytes(summary_path)
    try:
        summary = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ProposalError(f"{summary_path} cannot be read as JSON: {error}") from error
    missing = [key for key in SUMMARY_KEYS if not isinstance(summary, dict) or key not in summary]
    if missing:
        raise ProposalError(f"{summary_path} is not a summary written by gates.summary_document, it lacks {missing}.")
    number, document = _reviewed_contracts(directory, events)
    own = _own_arms(summary, rec, document)
    outcome = contracts.check(document, summary)
    shut = [gate for gate in ("same_code", "same_driver") if not summary["gates"][gate]["ok"]]
    if shut:
        raise ProposalError(
            f"The {' and '.join(shut)} gate failed, so no row of this summary can be compared, and nothing is "
            "recorded and the review is kept. Dispatch validate again."
        )
    failed = any(verdict == "fails" for result in outcome["results"] for verdict in result["points"].values())
    if outcome["problems"] and not failed:
        raise ProposalError(
            f"The summary cannot be compared with the contracts, and no contract failed on what it holds, so the "
            f"review is kept and nothing is recorded. Dispatch validate again. {' '.join(outcome['problems'])}"
        )
    strays = _stray_fingerprints(summary, own, ledger.last(events, "implemented")["data"]["fingerprint"])
    if strays:
        raise ProposalError(
            f"The rows {strays} of {workspace} were not measured on the code the last check passed, so they do not "
            "measure this round's change. Run them again on the current tree."
        )
    target = directory / "validate" / str(number)
    target.mkdir(parents=True, exist_ok=True)
    (target / "summary.json").write_bytes(raw)
    digest = _sha256(raw)
    ledger.append(directory, "validated", {"round": number, "summary": str(Path(summary_path).resolve()),
                                           "summary_sha256": digest})
    ledger.append(directory, "contracts", {"round": number, **outcome, "arms": _compared_arms(document, rec, summary)})
    return outcome


def cmd_judge(root: Path, round_id: str) -> dict[str, Any]:
    """Verify the frozen record and the chain, compute the verdict, write `verdict.json` and append `judged`."""
    directory, _, _, events, rec = round_state(root, round_id)
    _require(events, ("contracts", "judged", "analysed"), "judge")
    if record.sha256(_load_json(directory / ledger.RECORD)) != events[0]["data"]["record_sha256"]:
        raise ProposalError("record.json no longer matches the sha frozen at open.")
    number, document = _reviewed_contracts(directory, events)
    stored = _read_bytes(directory / "validate" / str(number) / "summary.json")
    if _sha256(stored) != ledger.last(events, "validated")["data"]["summary_sha256"]:
        raise ProposalError(f"validate/{number}/summary.json no longer matches the sha recorded when it was taken.")
    analysed = ledger.last(events, "analysed")
    amended = sorted({item["field"] for item in _amendments(events)} & set(record.PREDICTION_FIELDS))
    result = judge.verdict(
        rec,
        implemented=ledger.last(events, "implemented")["data"],
        contracts_doc=document,
        contracts_outcome=ledger.last(events, "contracts")["data"],
        summary=json.loads(stored),
        amended=amended,
        review_round=number,
        reviews=sum(1 for event in events if event["kind"] == "reviewed"),
        analysis=None if analysed is None else analysed["data"],
    )
    (directory / "verdict.json").write_text(json.dumps(result, indent=1) + "\n")
    ledger.append(directory, "judged", {"verdict": result["verdict"]})
    return result


def _unjudged_commits(tree: Path, events: Sequence[dict]) -> str | None:
    """Return a sentence naming the commits of `tree` past the head the last check passed, or None."""
    judged = ledger.last(events, "implemented")
    if judged is None:
        return None
    head = judged["data"]["head"]
    if runner.git(tree, "rev-parse", "HEAD") == head:
        return None
    if not runner.is_ancestor(tree, head, "HEAD"):
        return f"The head of {tree.name} is not a descendant of {head[:12]}, the tree the verdict saw."
    commits = runner.git(tree, "log", "--oneline", f"{head}..HEAD").splitlines()
    return (
        f"WARNING: {len(commits)} commits come after {head[:12]}, the tree the verdict saw, so the merge lands code "
        f"nothing measured: {'; '.join(commits)}."
    )


def _gone(root: Path, workspace: str) -> tuple[str | None, Path | None]:
    """
    Return why the dev workspace `workspace` is gone, or None, and the directory its row names, or None.

    A workspace is gone in exactly three cases: it is not registered, its status is not active, or its directory does
    not exist. A directory that exists but whose git reads fail is not gone, so the failure surfaces on the normal
    path.

    Raises:
        WorkspaceProblem: When `workspace ls` fails, since then nothing is known about the workspace.
    """
    try:
        row = runner.dev_row(root, workspace)
    except runner.NotRegistered as error:
        return str(error), None
    path = Path(row["path"])
    if row["status"] != "active":
        return f"The workspace {workspace} is {row['status']}, not active.", path
    if not path.is_dir():
        return f"The directory of the workspace {workspace} is missing.", path
    return None, path


def _is_worktree_top(tree: Path) -> bool:
    """Return whether git, run in `tree`, works on `tree` itself and not on a repository around it."""
    try:
        return Path(runner.git(tree, "rev-parse", "--show-toplevel")).resolve() == tree.resolve()
    except runner.WorkspaceProblem:
        return False


def _keep_what_is_left(
    tree: Path | None, base: str, directory: Path, since: float, spec: str | None, *, best_effort: bool
) -> dict[str, Any]:
    """
    Write the patch and copy the docs of `tree` into the ledger, and return what the closed event records of them.

    Args:
        tree (Path | None): The workspace directory, None when none is known.
        base (str): The commit the round opened at.
        directory (Path): The round's ledger directory.
        since (float): The time the round opened, as a POSIX timestamp.
        spec (str | None): The record's spec, relative to `tree`.
        best_effort (bool): Leave the patch out when `tree` is not a readable worktree, instead of raising. The docs
            are copied whenever `tree` exists.

    Returns:
        dict[str, Any]: `patch_sha256`, None when no patch was written, and `docs`, what `closing.copy_docs` returned.
    """
    patch = None
    docs: dict[str, list[str]] = {"copied": [], "skipped": []}
    if tree is not None and tree.is_dir():
        if not best_effort or _is_worktree_top(tree):
            try:
                patch = closing.write_patch(tree, base, directory / "change.patch")
            except runner.WorkspaceProblem:
                if not best_effort:
                    raise
        docs = closing.copy_docs(tree, directory / "docs", since=since, extra=[spec] if spec else [])
    return {"patch_sha256": patch, "docs": docs}


def _clear_pointer_of(root: Path, round_id: str) -> None:
    """Remove the implementing pointer when it names `round_id`, and leave it when it names another round."""
    main = runner.main_checkout(root)
    pointed = ledger.read_pointer(main)
    if pointed is not None and pointed["id"] == round_id:
        ledger.clear_pointer(main)


def cmd_close(root: Path, round_id: str, result: str, *, yes: bool) -> tuple[int, str]:
    """
    Close a round as `merged`, `discarded` or `kept`, or, without `yes`, only say what that would do.

    The patch and the docs are written before the workspace command runs, so a discarded workspace still leaves its
    change behind, and `closed` is appended only once everything succeeded. A round whose workspace is gone, because
    it was removed, merged or discarded by hand, closes as `discarded` or `kept` on the record alone, and the event
    says `"workspace": "gone"`. Nothing is merged from a workspace that is gone.

    Args:
        root (Path): Any checkout of the repository.
        round_id (str): The round to close.
        result (str): One of `ledger.RESULTS`.
        yes (bool): Do it, after the person agreed to the plan.

    Returns:
        tuple[int, str]: The exit code and the text to print.

    Raises:
        ProposalError: When the round is closed already, merges before it was judged, or merges from a workspace that
            is gone.
    """
    directory, workspace, _, events, rec = round_state(root, round_id)
    current = _require(events, tuple(s for s in ledger.STATES if s != "closed"), "close")
    if result == "merged" and current not in ("judged", "analysed"):
        raise ProposalError("A round merges only after judge has run.")
    why_gone, tree = _gone(root, workspace)
    if why_gone is not None:
        if result == "merged":
            raise ProposalError(f"Nothing can be merged from {workspace}. {why_gone}")
        if not yes:
            return 0, (
                f"{why_gone} Close {round_id} as {result} on the record alone: append closed with "
                '"workspace": "gone" and run no workspace command. The docs are kept whenever the '
                "directory exists, and a patch only if it is still a readable worktree."
            )
        kept = _keep_what_is_left(
            tree, rec["head_at_open"], directory, ledger.opened_at(events), rec["source"].get("spec"),
            best_effort=True,
        )
        ledger.append(directory, "closed", {"result": result, "workspace": "gone", **kept})
        _clear_pointer_of(root, round_id)
        return 0, f"Closed {round_id} as {result}, its workspace being gone."
    if not _is_worktree_top(tree):
        raise ProposalError(
            f"The directory {tree} of the active workspace {workspace} is not the top of a worktree, so git there "
            "would read another repository. Nothing is closed."
        )
    verb = {"merged": "merge", "discarded": "discard"}.get(result)
    lines = [
        f"Write change.patch, the diff of {workspace} against {rec['head_at_open'][:12]}, untracked files left out.",
        "Copy the record's spec and the specs and plans under docs/superpowers written since the round opened.",
    ]
    beyond = _unjudged_commits(tree, events) if result == "merged" else None
    if beyond:
        lines.append(beyond)
    if verb is None:
        lines.append(f"Leave {workspace} live, for a later round in it or a workspace forked from it.")
    else:
        plan = runner.workspace(root, verb, workspace, check=False)
        if plan.returncode != 0:
            return 1, (plan.stderr or plan.stdout).strip()
        lines.append(plan.stdout.strip())
    if not yes:
        return 0, "\n".join(lines)
    head = runner.git(tree, "rev-parse", "HEAD")
    kept = _keep_what_is_left(
        tree, rec["head_at_open"], directory, ledger.opened_at(events), rec["source"].get("spec"), best_effort=False
    )
    if verb is not None:
        done = runner.workspace(root, verb, workspace, "--yes", check=False)
        if done.returncode != 0:
            return 1, (done.stderr or done.stdout).strip()
    ledger.append(directory, "closed", {"result": result, "head": head, **kept})
    _clear_pointer_of(root, round_id)
    return 0, f"Closed {round_id} as {result}." + (f" {beyond}" if beyond else "")


def cmd_reseal(root: Path, round_id: str) -> str:
    """
    Rewrite a round's lost sidecar from its chain, and return the sha it sealed at.

    `round_state` is deliberately not used, because it verifies and a lost sidecar is exactly what makes that fail.

    Raises:
        ProposalError: When the round has no events or its chain is not intact.
    """
    workspace, n = ledger.parse_id(round_id)
    directory = ledger.round_dir(runner.main_checkout(root), workspace, n)
    if not (directory / ledger.EVENTS).is_file():
        raise ProposalError(f"There is no round {round_id} to reseal.")
    return ledger.reseal(directory)


def cmd_repoint(root: Path, round_id: str) -> str:
    """
    Rebuild the pointer for `round_id` from the one-slot scan and the registry, and return what it names.

    The pointer is derived state, so losing it must not end a round. This refuses unless `round_id` is the one
    non-interactive round holding the slot, which keeps it from aiming the write guard at any other round.

    Raises:
        ProposalError: When the round does not hold the slot, or is not a non-interactive round.
    """
    main = runner.main_checkout(root)
    workspace, n = ledger.parse_id(round_id)
    directory = ledger.round_dir(main, workspace, n)
    if not (directory / ledger.EVENTS).is_file():
        raise ProposalError(f"There is no round {round_id} to point at.")
    busy = _unclosed_noninteractive(main)
    open_ones = [found for found, kind, _ in busy if kind == "open"]
    if open_ones != [round_id]:
        raise ProposalError(
            f"repoint aims at the one non-interactive round being implemented, which is "
            f"{open_ones or 'none'}, not {round_id}."
        )
    tree = tree_of(root, workspace)
    ledger.write_pointer(main, round_id, workspace, tree)
    return str(tree)


def _cmd_analysed(root: Path, round_id: str, hypotheses_path: Path) -> None:
    directory, _, _, events, _ = round_state(root, round_id)
    _require(events, ("judged", "analysed"), "analysed")
    conclusion = _hypotheses().load_conclusion(Path(hypotheses_path))
    if conclusion is None:
        raise ProposalError(f"{hypotheses_path} has no conclusion yet.")
    ledger.append(directory, "analysed", {
        "hypotheses": str(Path(hypotheses_path).resolve()), "summary": conclusion.summary,
        "confidence": conclusion.confidence, "verdicts": list(conclusion.verdicts),
    })


def _cmd_amend(root: Path, round_id: str, field: str, raw: str, by: str) -> None:
    directory, _, _, events, rec = round_state(root, round_id)
    _require(events, tuple(s for s in ledger.STATES if s != "closed"), "amend")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ProposalError(f"--value is not JSON: {error}") from error
    problem = record.amend_problem(rec, field, value, by)
    if problem:
        raise ProposalError(problem)
    runs = sum(1 for event in events if event["kind"] == "dev_run")
    ledger.append(directory, "amend", {"field": field, "value": value, "by": by, "dev_runs": runs})


def _listed(directory: Path, round_id: str) -> dict[str, Any]:
    """Return the row `ls` shows for the round at `directory`, a `broken` row when the round cannot be read."""
    try:
        broken = ledger.verify(directory)
        events = ledger.read(directory)
        if broken:
            raise ProposalError(f"The ledger is not intact: {broken}")
        rec = record.effective(_load_json(directory / ledger.RECORD), _amendments(events))
    except ProposalError as error:
        return {"id": round_id, "mode": None, "kind": None, "state": "broken", "change": None,
                "problems": str(error)}
    return {"id": rec["id"], "mode": rec["mode"], "kind": rec["kind"], "state": ledger.state(events),
            "change": rec["change"]}


def _listing(root: Path) -> list[dict[str, Any]]:
    main = runner.main_checkout(root)
    return [
        _listed(ledger.round_dir(main, workspace, n), f"{workspace}/{n}") for workspace, n in ledger.all_rounds(main)
    ]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="proposal", description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=ROOT, help="Any checkout of the repository.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("open").add_argument("--record", type=Path, required=True)
    noter = sub.add_parser("note")
    noter.add_argument("id")
    noter.add_argument("text")
    amender = sub.add_parser("amend")
    amender.add_argument("id")
    amender.add_argument("field")
    amender.add_argument("--value", required=True, help="The new value, as JSON.")
    amender.add_argument("--by", choices=("person", "agent"), required=True)
    sub.add_parser("scope").add_argument("id")
    checker = sub.add_parser("check")
    checker.add_argument("id")
    checker.add_argument("--dry-run", action="store_true", help="Check only, appending nothing.")
    reviewer = sub.add_parser("reviewed")
    reviewer.add_argument("id")
    reviewer.add_argument("--from", dest="source", type=Path, required=True)
    validator = sub.add_parser("validated")
    validator.add_argument("id")
    validator.add_argument("--summary", type=Path, required=True)
    sub.add_parser("judge").add_argument("id")
    developer = sub.add_parser("dev")
    developer.add_argument("id")
    developer.add_argument("--point", type=Path, required=True, help="A JSON file holding one point's spec.")
    developer.add_argument("--script", required=True, help="A driver path relative to the workspace.")
    analyser = sub.add_parser("analysed")
    analyser.add_argument("id")
    analyser.add_argument("--hypotheses", type=Path, required=True)
    closer = sub.add_parser("close")
    closer.add_argument("id")
    closer.add_argument("--as", dest="result", choices=ledger.RESULTS, required=True)
    closer.add_argument("--yes", action="store_true", help="Also do it, after the person agreed to the plan.")
    sub.add_parser("status").add_argument("id")
    sub.add_parser("reseal").add_argument("id")
    sub.add_parser("repoint").add_argument("id")
    sub.add_parser("record").add_argument("id")
    sub.add_parser("ls").add_argument("--json", action="store_true")
    sub.add_parser("guard", help="The PreToolUse hook of the proposal subagent, reading the payload on stdin.")
    sub.add_parser("guard-bash", help="The PreToolUse hook of the proposal subagent on Bash, reading stdin.")
    return parser


def _require_main_copy(root: Path) -> None:
    """
    Raise unless this code is the main checkout's own copy.

    A round that ran the `proposal`, `permissions.json` or `judge.py` of its own workspace would decide its own path
    classes and verdict, so only the main checkout's copy runs.

    Raises:
        ProposalError: When this package is not the one inside the main checkout of the repository of `root`.
    """
    main = runner.main_checkout(root)
    if Path(runner.ROOT).resolve() != Path(main).resolve():
        raise ProposalError(
            f"This copy of proposal lives in {runner.ROOT}, and rounds run only the main checkout's copy in {main}."
        )


def _do_guard(root: Path, args: argparse.Namespace) -> int:
    code, said = cmd_guard(root, sys.stdin.read())
    _report(said)
    return code


def _do_guard_bash(root: Path, args: argparse.Namespace) -> int:
    code, said = cmd_guard_bash(root, sys.stdin.read())
    _report(said)
    return code


def _do_note(root: Path, args: argparse.Namespace) -> int:
    directory, _, _, events, _ = round_state(root, args.id)
    _require(events, tuple(s for s in ledger.STATES if s != "closed"), "note")
    ledger.append(directory, "note", {"text": args.text})
    return 0


def _do_scope(root: Path, args: argparse.Namespace) -> int:
    _, workspace, _, _, rec = round_state(root, args.id)
    paths = runner.changed_paths(tree_of(root, workspace), rec["head_at_open"])
    print(json.dumps(scope.report(paths, scope.load_classes()), indent=1))
    return 0


def _do_check(root: Path, args: argparse.Namespace) -> int:
    result = cmd_check(root, args.id, dry_run=args.dry_run)
    print(json.dumps(result, indent=1))
    return 0 if result["ok"] else 1


def _do_validated(root: Path, args: argparse.Namespace) -> int:
    outcome = cmd_validated(root, args.id, args.summary)
    print(json.dumps(outcome, indent=1))
    return 0 if outcome["ok"] else 1


def _do_dev(root: Path, args: argparse.Namespace) -> int:
    result = cmd_dev(root, args.id, args.point, args.script)
    print(json.dumps(result, indent=1))
    return 0 if result["returncode"] == 0 else 1


def _do_status(root: Path, args: argparse.Namespace) -> int:
    _, _, _, events, _ = round_state(root, args.id)
    current = ledger.state(events)
    print(json.dumps({"id": args.id, "state": current, "next": NEXT[current]}, indent=1))
    return 0


def _do_record(root: Path, args: argparse.Namespace) -> int:
    *_, rec = round_state(root, args.id)
    print(json.dumps(rec, indent=1, sort_keys=True))
    return 0


def _do_close(root: Path, args: argparse.Namespace) -> int:
    code, text = cmd_close(root, args.id, args.result, yes=args.yes)
    print(text, file=sys.stdout if code == 0 else sys.stderr)
    return code


def _do_ls(root: Path, args: argparse.Namespace) -> int:
    listing = _listing(root)
    if args.json:
        print(json.dumps(listing, indent=1))
    else:
        for item in listing:
            print(f"{item['id']}  {item['state']}  {item['mode']}  {item['kind']}  {item['change']}"
                  + (f"  {item['problems']}" if "problems" in item else ""))
    return 0


def _do_simple(action):
    """Return a handler that runs `action(root, args)` and exits 0."""

    def handler(root: Path, args: argparse.Namespace) -> int:
        action(root, args)
        return 0

    return handler


HANDLERS = {
    "open": _do_simple(lambda root, args: print(cmd_open(root, args.record))),
    "note": _do_note,
    "amend": _do_simple(lambda root, args: _cmd_amend(root, args.id, args.field, args.value, args.by)),
    "scope": _do_scope,
    "check": _do_check,
    "reviewed": _do_simple(lambda root, args: print(cmd_reviewed(root, args.id, args.source))),
    "validated": _do_validated,
    "dev": _do_dev,
    "judge": _do_simple(lambda root, args: print(json.dumps(cmd_judge(root, args.id), indent=1))),
    "analysed": _do_simple(lambda root, args: _cmd_analysed(root, args.id, args.hypotheses)),
    "status": _do_status,
    "reseal": _do_simple(lambda root, args: print(cmd_reseal(root, args.id))),
    "repoint": _do_simple(lambda root, args: print(cmd_repoint(root, args.id))),
    "record": _do_record,
    "close": _do_close,
    "ls": _do_ls,
    "guard": _do_guard,
    "guard-bash": _do_guard_bash,
}
"""The handler of every subcommand, each taking the root and the parsed arguments and returning the exit code."""


def _report(text: str) -> None:
    """Print `text` on stderr when there is any, and say nothing when stderr is gone, since the exit code decides."""
    if text:
        with contextlib.suppress(OSError):
            print(text, file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run one command and return its exit code.

    `guard` and `guard-bash` are the only commands that catch every exception, because a hook that exits 1 lets the
    tool call proceed and only an exit of 2 refuses it.
    """
    args = _parser().parse_args(argv)
    try:
        _require_main_copy(args.root)
        return HANDLERS[args.command](args.root, args)
    except ProposalError as error:
        _report(f"proposal: {error}")
        return 2
    except Exception as error:
        if args.command not in ("guard", "guard-bash"):
            raise
        _report(f"proposal {args.command} refuses because it could not decide: {type(error).__name__}: {error}")
        return 2
