"""Keep the analysis agent's deepening as a tree of hypotheses, and say when the tree may stop.

A node is one hypothesis: a claim, the prediction that would confirm it, and what would refute it.
Those three are frozen when the node is added, so the evidence cannot rewrite what was predicted.
The agent then writes the probes or readers the prediction calls for, reads the logs, and concludes
the node with a status, a confidence and pointers to the files that justify it. A concluded node may
get children that go one level deeper. The tree holds at most `MAX_ROOTS` roots and goes at most
`MAX_DEPTH` deep, which are the only limits on its size.

Confidence is the agent's confidence in the node's *conclusion*, so a refuted hypothesis held at 0.9
counts as understood. An `inconclusive` node never does: the tree may stop when no node is left open and every
node is confirmed or refuted at `THRESHOLD`.

A conclusion is written once, after the nodes. It answers the questions the analysis started from, and it must
account for every node: each one is either something the answer rests on, or named as unresolved. It is never
more confident than the weakest node it rests on. Concluded nodes are not rewritten, but an erratum can be
appended to one.

Usage:
    python workflow/analysis/scripts/hypotheses.py add --file <hypotheses.json> --claim ... \\
        --prediction ... --refutes-if ... --phenomenon ... [--parent H1] \\
        [--observation O3 --observations-file observations.json]
    python workflow/analysis/scripts/hypotheses.py conclude --file <hypotheses.json> --id H1 \\
        --status confirmed --confidence 0.85 --observed ... --evidence path#where::note ... \\
        --tool probe:name [--not-replayable]
    python workflow/analysis/scripts/hypotheses.py erratum --file <hypotheses.json> --id H1 --text ...
    python workflow/analysis/scripts/hypotheses.py decide --file <hypotheses.json>
    python workflow/analysis/scripts/hypotheses.py synthesize --file <hypotheses.json> --summary ... \\
        --answer "question::answer" --rests-on H1 --rests-on H2 --unresolved H4 --confidence 0.8 \\
        --verdict "O1::explained" --verdict "O2::expectation_met" --observations-file observations.json
    python workflow/analysis/scripts/hypotheses.py render --file <hypotheses.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]

MAX_ROOTS = 10
MAX_DEPTH = 10
THRESHOLD = 0.8
UNEVIDENCED_CAP = 0.5
CONCLUSIONS = ("confirmed", "refuted", "inconclusive")
TOOL_KINDS = ("reader", "probe", "figure")
VERDICTS = ("explained", "unexplained", "expectation_met", "expectation_unmet")


@dataclass(frozen=True)
class Node:
    """One hypothesis. `claim`, `prediction`, `refutes_if`, `parent` and `observation` never
    change after `add`. A root's `observation` names the `observations.json` entry it explains.
    A child has none of its own, since it explains the same observation its ancestor root does."""

    id: str
    claim: str
    prediction: str
    refutes_if: str
    phenomenon: str
    observation: str | None = None
    parent: str | None = None
    status: str = "open"
    confidence: float | None = None
    observed: str = ""
    evidence: tuple[dict[str, str], ...] = ()
    tools: tuple[dict[str, str], ...] = ()
    capped: bool = False
    errata: tuple[str, ...] = ()


@dataclass(frozen=True)
class Conclusion:
    """What the whole tree says. `rests_on` and `unresolved` together name every node exactly once."""

    summary: str
    answers: tuple[dict[str, str], ...]
    rests_on: tuple[str, ...]
    unresolved: tuple[str, ...]
    confidence: float
    capped: bool = False
    verdicts: tuple[dict[str, str], ...] = ()


@dataclass(frozen=True)
class Decision:
    """Whether to keep going, and why. `kind` says who may act on a stop."""

    proceed: bool
    reason: str
    kind: str
    open: tuple[str, ...] = field(default=())
    below_threshold: tuple[str, ...] = field(default=())
    conclusion: str = "missing"


def load(path: Path) -> list[Node]:
    """Read the nodes of a tree. A missing file is an empty tree."""
    if not path.is_file():
        return []
    nodes = []
    for raw in json.loads(path.read_text())["nodes"]:
        fields = {**raw, "evidence": tuple(raw["evidence"]), "tools": tuple(raw["tools"])}
        fields["errata"] = tuple(raw.get("errata", ()))
        fields.setdefault("observation", None)
        nodes.append(Node(**fields))
    return nodes


def load_conclusion(path: Path) -> Conclusion | None:
    """Read the conclusion of a tree, or None when it has none yet."""
    if not path.is_file():
        return None
    raw = json.loads(path.read_text()).get("conclusion")
    if raw is None:
        return None
    return Conclusion(
        **{
            **raw,
            "answers": tuple(raw["answers"]),
            "rests_on": tuple(raw["rests_on"]),
            "unresolved": tuple(raw["unresolved"]),
            "verdicts": tuple(raw.get("verdicts", ())),
        }
    )


def save(path: Path, nodes: list[Node], conclusion: Conclusion | None = None) -> None:
    """Write a tree, creating the directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "nodes": [asdict(node) for node in nodes],
        "conclusion": None if conclusion is None else asdict(conclusion),
    }
    path.write_text(json.dumps(payload, indent=1))


def _find(nodes: list[Node], node_id: str) -> Node:
    for node in nodes:
        if node.id == node_id:
            return node
    raise KeyError(f"No node {node_id!r} in the tree.")


def depth(nodes: list[Node], node: Node) -> int:
    """Return 1 for a root, 2 for its child, and so on."""
    level = 1
    while node.parent is not None:
        node = _find(nodes, node.parent)
        level += 1
    return level


def add(
    nodes: list[Node],
    *,
    claim: str,
    prediction: str,
    refutes_if: str,
    phenomenon: str,
    observation: str | None = None,
    observations: list[dict[str, Any]] | None = None,
    parent: str | None = None,
) -> list[Node]:
    """
    Add an open hypothesis.

    Args:
        nodes (list[Node]): The tree so far.
        claim (str): What is believed to explain the phenomenon.
        prediction (str): What the logs or a probe will show if the claim is true.
        refutes_if (str): What they will show if it is false.
        phenomenon (str): Free-text label that groups competing hypotheses for the report.
        observation (str | None): Required for a root: the id of the `observations.json` entry
            this tree explains. A child leaves this None, since it explains the same observation
            its root does.
        observations (list[dict] | None): The loaded `observations.json` entries (each at least
            `{"id": ..., "source": ...}`), checked against when `observation` is given.
        parent (str | None): A concluded node this one goes deeper under. None for a root.

    Returns:
        list[Node]: The tree with the new node appended, ids assigned as H1, H2, ...

    Raises:
        ValueError: A field is empty, the tree already holds `MAX_ROOTS` roots, the new node would
            sit deeper than `MAX_DEPTH`, the parent is open or invalid, a root has no `observation`
            or names one absent from `observations` or one whose `source` is `"figure"`, or a child
            was given an `observation`.
        KeyError: The parent does not exist.
    """
    fields = {"claim": claim, "prediction": prediction, "refutes_if": refutes_if, "phenomenon": phenomenon}
    for name, text in fields.items():
        if not text.strip():
            raise ValueError(f"A hypothesis needs a non-empty {name}.")
    if parent is None:
        if sum(node.parent is None for node in nodes) >= MAX_ROOTS:
            raise ValueError(f"The tree already holds {MAX_ROOTS} roots, which is the limit.")
        if not observation or not observation.strip():
            raise ValueError("A root hypothesis must cite the observation it explains.")
        found = next((o for o in (observations or []) if o["id"] == observation), None)
        if found is None:
            raise ValueError(f"No observation {observation!r} in the observations given.")
        if found["source"] == "figure":
            raise ValueError(
                f"Observation {observation!r} is source=figure: no reader has confirmed it in the "
                "streams yet, so it cannot be a hypothesis root."
            )
    else:
        if observation is not None:
            raise ValueError("Only a root cites an observation. A child explains the same one its root does.")
        above = _find(nodes, parent)
        if above.status in ("open", "invalid"):
            raise ValueError(f"Node {parent} is {above.status}, so nothing can go deeper under it.")
        if depth(nodes, above) >= MAX_DEPTH:
            raise ValueError(f"Node {parent} is already at depth {MAX_DEPTH}, which is the limit.")
    node = Node(
        id=f"H{len(nodes) + 1}",
        claim=claim,
        prediction=prediction,
        refutes_if=refutes_if,
        phenomenon=phenomenon,
        observation=observation,
        parent=parent,
    )
    return [*nodes, node]


def _pointer_exists(pointer: str, root: Path) -> bool:
    """A pointer is a file path, optionally followed by `#` and a line, key or note."""
    path = Path(pointer.split("#", 1)[0])
    return (path if path.is_absolute() else root / path).is_file()


def conclude(
    nodes: list[Node],
    node_id: str,
    *,
    status: str,
    confidence: float,
    observed: str,
    evidence: list[dict[str, str]] | None = None,
    tools: list[dict[str, str]] | None = None,
    fidelity_ok: bool = True,
    replayable: bool = True,
    root: Path = ROOT,
) -> list[Node]:
    """
    Conclude an open node.

    Args:
        nodes (list[Node]): The tree so far.
        node_id (str): The node to conclude. It must be open.
        status (str): One of `CONCLUSIONS`. Ignored when `fidelity_ok` is False.
        confidence (float): Confidence in the conclusion, between 0 and 1.
        observed (str): What the logs or probe showed.
        evidence (list[dict]): `{"pointer": "<file>#<where>", "note": ...}` items. Each file must exist.
            A node with none is capped at `UNEVIDENCED_CAP`.
        tools (list[dict]): `{"kind": "reader" | "probe" | "figure", "name": ...}` items used.
        fidelity_ok (bool): Whether the replay behind this conclusion passed the fidelity gate.
        replayable (bool): False for a node whose evidence comes from a real verl/psrl bundle,
            which cannot be replayed with a probe attached.
        root (Path): What a relative evidence pointer is resolved against.

    Returns:
        list[Node]: The tree with the node concluded. `invalid` when the fidelity gate failed.

    Raises:
        ValueError: The node is not open, the status or a tool kind is unknown, the confidence is outside
            0 to 1, an evidence pointer names a file that does not exist, or a non-reader tool is used
            when replayable is False.
    """
    node = _find(nodes, node_id)
    if node.status != "open":
        raise ValueError(f"Node {node_id} is already {node.status}, and its conclusion cannot be rewritten.")
    if status not in CONCLUSIONS:
        raise ValueError(f"Status must be one of {CONCLUSIONS}, not {status!r}.")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"Confidence must be between 0 and 1, not {confidence}.")
    evidence = evidence or []
    tools = tools or []
    for item in tools:
        if item.get("kind") not in TOOL_KINDS:
            raise ValueError(f"A tool kind must be one of {TOOL_KINDS}, not {item.get('kind')!r}.")
    if not replayable and any(item.get("kind") != "reader" for item in tools):
        raise ValueError(
            "This node's evidence comes from a bundle that cannot be rerun (source is not sim), "
            "so only reader tools are allowed."
        )
    missing = [item["pointer"] for item in evidence if not _pointer_exists(item["pointer"], root)]
    if missing:
        raise ValueError(f"Evidence points at files that do not exist: {missing}.")
    capped = not evidence and confidence > UNEVIDENCED_CAP
    done = replace(
        node,
        status=status if fidelity_ok else "invalid",
        confidence=min(confidence, UNEVIDENCED_CAP) if not evidence else confidence,
        observed=observed,
        evidence=tuple(evidence),
        tools=tuple(tools),
        capped=capped,
    )
    return [done if item.id == node_id else item for item in nodes]


def erratum(nodes: list[Node], node_id: str, text: str) -> list[Node]:
    """
    Append a correction to a concluded node. The conclusion itself stays as written.

    Raises:
        ValueError: The node is still open, or the text is empty.
    """
    node = _find(nodes, node_id)
    if node.status == "open":
        raise ValueError(f"Node {node_id} is still open, so there is no conclusion to correct.")
    if not text.strip():
        raise ValueError("An erratum needs text.")
    return [replace(item, errata=(*item.errata, text)) if item.id == node_id else item for item in nodes]


def _weak(node: Node) -> bool:
    """Whether a concluded node is too weak for the tree to count it as understood."""
    return node.status not in ("open", "invalid") and (node.status == "inconclusive" or node.confidence < THRESHOLD)


def synthesize(
    nodes: list[Node],
    *,
    summary: str,
    answers: list[dict[str, str]],
    rests_on: list[str],
    unresolved: list[str],
    confidence: float,
    verdicts: list[dict[str, str]],
    observation_ids: list[str],
) -> Conclusion:
    """
    Write the conclusion of a finished tree.

    Args:
        nodes (list[Node]): The tree. No node may be open or invalid.
        summary (str): What the analysis established, in a few sentences.
        answers (list[dict]): `{"question": ..., "answer": ...}`, one per question the analysis started from.
        rests_on (list[str]): Ids of the nodes the answers rest on.
        unresolved (list[str]): Ids of the nodes the answers do not rest on. Every weak node must be here.
        confidence (float): Confidence in the whole conclusion. It is capped at the lowest confidence among
            `rests_on`.
        verdicts (list[dict]): {"observation": <id>, "verdict": <one of VERDICTS>}, one per
            observation the session produced.
        observation_ids (list[str]): Every observation's id, so a missing or duplicated verdict is caught.

    Returns:
        Conclusion: The conclusion, with `capped` set when the confidence was lowered.

    Raises:
        ValueError: A node is open or invalid, the tree is empty, an answer is empty, the two lists overlap,
            miss a node, or name an unknown one, a weak node is listed in `rests_on`, a verdict is not one
            of VERDICTS, or verdicts and observation_ids do not name exactly the same set once each.
    """
    if not nodes:
        raise ValueError("There is nothing to conclude from an empty tree.")
    stuck = [node.id for node in nodes if node.status in ("open", "invalid")]
    if stuck:
        raise ValueError(f"Nodes {stuck} are open or invalid, so the tree is not ready for a conclusion.")
    if (
        not summary.strip()
        or not answers
        or any(not a.get("question", "").strip() or not a.get("answer", "").strip() for a in answers)
    ):
        raise ValueError("A conclusion needs a summary and, for each question, both the question and its answer.")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"Confidence must be between 0 and 1, not {confidence}.")
    ids = {node.id for node in nodes}
    named = [*rests_on, *unresolved]
    if set(named) - ids:
        raise ValueError(f"Unknown nodes {sorted(set(named) - ids)}.")
    if len(named) != len(set(named)) or set(named) != ids:
        raise ValueError(
            f"rests_on and unresolved must name every node exactly once, missing {sorted(ids - set(named))}."
        )
    weak = [node.id for node in nodes if _weak(node) and node.id in rests_on]
    if weak:
        raise ValueError(f"Nodes {weak} are inconclusive or below {THRESHOLD}, so they belong in unresolved.")
    if not rests_on:
        raise ValueError("A conclusion must rest on at least one node.")
    bad_verdicts = [v["verdict"] for v in verdicts if v.get("verdict") not in VERDICTS]
    if bad_verdicts:
        raise ValueError(f"Each verdict must be one of {VERDICTS}, not {bad_verdicts}.")
    named_obs = [v["observation"] for v in verdicts]
    if len(named_obs) != len(set(named_obs)) or set(named_obs) != set(observation_ids):
        raise ValueError(
            "verdicts must name every observation exactly once, missing "
            f"{sorted(set(observation_ids) - set(named_obs))}."
        )
    ceiling = min(_find(nodes, node_id).confidence for node_id in rests_on)
    return Conclusion(
        summary=summary,
        answers=tuple(answers),
        rests_on=tuple(rests_on),
        unresolved=tuple(unresolved),
        confidence=min(confidence, ceiling),
        capped=confidence > ceiling,
        verdicts=tuple(verdicts),
    )


def _can_grow(nodes: list[Node]) -> bool:
    """Whether any hypothesis could still be added: a free root, or a concluded node with room under it."""
    if sum(node.parent is None for node in nodes) < MAX_ROOTS:
        return True
    return any(node.status in CONCLUSIONS and depth(nodes, node) < MAX_DEPTH for node in nodes)


def decide(nodes: list[Node], conclusion: Conclusion | None = None) -> Decision:
    """
    Decide whether the tree may grow or conclude further.

    Returns:
        Decision: `kind` is "invalid" when a node's replay failed the fidelity gate, "converged" (a stop) when no
            node is open and every node is confirmed or refuted at `THRESHOLD`, "cap" when nothing more can be
            added and the tree is not converged, and "continue" otherwise. `invalid` and `cap` are mechanical and
            anyone may apply them. `converged` is a judgment about the diagnosis and belongs to the caller's model.
            `conclusion` is "missing", "stale" when the tree has nodes the conclusion does not account for, or
            "current".
    """
    open_ids = tuple(node.id for node in nodes if node.status == "open")
    low = tuple(node.id for node in nodes if _weak(node))
    broken = [node.id for node in nodes if node.status == "invalid"]
    if conclusion is None:
        state = "missing"
    else:
        state = "current" if {*conclusion.rests_on, *conclusion.unresolved} == {n.id for n in nodes} else "stale"
    if broken:
        return Decision(
            False,
            f"Node(s) {broken} replayed to a different run than their row, so their numbers are invalid.",
            "invalid",
            conclusion=state,
        )
    if nodes and not open_ids and not low:
        return Decision(
            False, f"All {len(nodes)} nodes are concluded at or above {THRESHOLD}.", "converged", conclusion=state
        )
    if not open_ids and not _can_grow(nodes):
        return Decision(
            False,
            f"The tree is full ({MAX_ROOTS} roots, depth {MAX_DEPTH}); {len(low)} nodes are below {THRESHOLD}.",
            "cap",
            open_ids,
            low,
            state,
        )
    return Decision(True, f"{len(open_ids)} open and {len(low)} below {THRESHOLD}.", "continue", open_ids, low, state)


def render(nodes: list[Node], conclusion: Conclusion | None = None) -> str:
    """Return the tree as an indented outline, one line per node, then the conclusion, for the report."""
    children: dict[str | None, list[Node]] = {}
    for node in nodes:
        children.setdefault(node.parent, []).append(node)
    lines: list[str] = []

    def walk(parent: str | None, level: int) -> None:
        for node in children.get(parent, []):
            score = "-" if node.confidence is None else f"{node.confidence:.2f}"
            flag = " (capped: no evidence)" if node.capped else ""
            note = f" [{len(node.errata)} erratum]" if node.errata else ""
            tag = f" <- {node.observation}" if node.observation else ""
            lines.append(
                f"{'  ' * level}{node.id} [{node.phenomenon}]{tag} {node.status} {score}{flag}{note}: {node.claim}"
            )
            walk(node.id, level + 1)

    walk(None, 0)
    if conclusion is not None:
        flag = " (capped by the weakest node it rests on)" if conclusion.capped else ""
        lines.append(f"CONCLUSION {conclusion.confidence:.2f}{flag}: {conclusion.summary}")
        lines.extend(f"  Q: {a['question']}\n  A: {a['answer']}" for a in conclusion.answers)
        lines.append(
            f"  rests on: {', '.join(conclusion.rests_on)}; unresolved: {', '.join(conclusion.unresolved) or 'none'}"
        )
        if conclusion.verdicts:
            lines.append(
                "  verdicts: " + ", ".join(f"{v['observation']}={v['verdict']}" for v in conclusion.verdicts)
            )
    return "\n".join(lines)


def _tools(items: list[str]) -> list[dict[str, str]]:
    """Split `<kind>:<name>` items."""
    return [dict(zip(("kind", "name"), item.partition(":")[::2])) for item in items]


def _split(items: list[str], first: str, second: str) -> list[dict[str, str]]:
    """Split `<first>::<second>` items; a missing second half is empty."""
    return [dict(zip((first, second), [*item.split("::", 1), ""])) for item in items]


def main(argv: list[str] | None = None) -> int:
    """Run one subcommand on a tree file. `decide` exits 0 to continue and 1 to stop."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("add", "conclude", "erratum", "decide", "synthesize", "render"):
        sub.choices[name] = sub.add_parser(name)
        sub.choices[name].add_argument("--file", type=Path, required=True)
    adder = sub.choices["add"]
    for flag in ("claim", "prediction", "refutes-if", "phenomenon"):
        adder.add_argument(f"--{flag}", required=True)
    adder.add_argument("--parent")
    adder.add_argument("--observation")
    adder.add_argument(
        "--observations-file", type=Path, help="observations.json, checked when --observation is given"
    )
    ender = sub.choices["conclude"]
    ender.add_argument("--id", required=True)
    ender.add_argument("--status", required=True, choices=CONCLUSIONS)
    ender.add_argument("--confidence", type=float, required=True)
    ender.add_argument("--observed", required=True)
    ender.add_argument("--evidence", action="append", default=[], help="<file>#<where>[::<note>], repeatable")
    ender.add_argument("--tool", action="append", default=[], help="<kind>:<name>, repeatable")
    ender.add_argument("--fidelity-failed", action="store_true")
    ender.add_argument("--not-replayable", action="store_true")
    fixer = sub.choices["erratum"]
    fixer.add_argument("--id", required=True)
    fixer.add_argument("--text", required=True)
    closer = sub.choices["synthesize"]
    closer.add_argument("--summary", required=True)
    closer.add_argument("--answer", action="append", default=[], help="<question>::<answer>, repeatable")
    closer.add_argument("--rests-on", action="append", default=[])
    closer.add_argument("--unresolved", action="append", default=[])
    closer.add_argument("--confidence", type=float, required=True)
    closer.add_argument("--verdict", action="append", default=[], help="<observation_id>::<verdict>, repeatable")
    closer.add_argument("--observations-file", type=Path, required=True)
    args = parser.parse_args(argv)

    nodes = load(args.file)
    conclusion = load_conclusion(args.file)
    if args.command == "add":
        obs_list = []
        if args.observations_file is not None:
            obs_list = json.loads(args.observations_file.read_text())["observations"]
        nodes = add(
            nodes,
            claim=args.claim,
            prediction=args.prediction,
            refutes_if=args.refutes_if,
            phenomenon=args.phenomenon,
            observation=args.observation,
            observations=obs_list,
            parent=args.parent,
        )
        save(args.file, nodes, conclusion)
        print(nodes[-1].id)
        return 0
    if args.command == "conclude":
        nodes = conclude(
            nodes,
            args.id,
            status=args.status,
            confidence=args.confidence,
            observed=args.observed,
            evidence=_split(args.evidence, "pointer", "note"),
            tools=_tools(args.tool),
            fidelity_ok=not args.fidelity_failed,
            replayable=not args.not_replayable,
        )
        save(args.file, nodes, conclusion)
        print(_find(nodes, args.id).status)
        return 0
    if args.command == "erratum":
        save(args.file, erratum(nodes, args.id, args.text), conclusion)
        return 0
    if args.command == "synthesize":
        obs_ids = [o["id"] for o in json.loads(args.observations_file.read_text())["observations"]]
        conclusion = synthesize(
            nodes,
            summary=args.summary,
            answers=_split(args.answer, "question", "answer"),
            rests_on=args.rests_on,
            unresolved=args.unresolved,
            confidence=args.confidence,
            verdicts=_split(args.verdict, "observation", "verdict"),
            observation_ids=obs_ids,
        )
        save(args.file, nodes, conclusion)
        print(f"{conclusion.confidence:.2f}")
        return 0
    if args.command == "render":
        print(render(nodes, conclusion))
        return 0
    decision = decide(nodes, conclusion)
    payload: dict[str, Any] = {
        "proceed": decision.proceed,
        "kind": decision.kind,
        "reason": decision.reason,
        "open": list(decision.open),
        "below_threshold": list(decision.below_threshold),
        "conclusion": decision.conclusion,
    }
    print(json.dumps(payload, indent=2))
    return 0 if decision.proceed else 1


if __name__ == "__main__":
    sys.exit(main())
