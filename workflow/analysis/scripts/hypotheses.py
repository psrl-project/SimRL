"""Keep the analysis agent's deepening as a tree of questions and hypotheses, and say when it may stop.

A question asks why something happened. Under it go two or more competing hypotheses, each a claim, the
prediction that would confirm it, what would refute it, the mechanism it rests on and the tests that
would tell it apart from its siblings. Those are frozen when the hypothesis is added, though a test may
be appended while it is still open. A concluded hypothesis may get narrower child questions. A root
question cites an observation. A question's status is derived from its hypotheses and never set.

Confidence is in a hypothesis's *conclusion*, so a refuted claim held at 0.9 counts as understood. The
tree may stop when nothing is open, every hypothesis is confirmed or refuted at `THRESHOLD` or has been
explicitly accepted as unresolved by `accept_unresolved`, and every question is answered or has been
explicitly closed as unresolved by `close_question`. The conclusion is written once, answers every root
question by id, and is never more confident than the weakest hypothesis it rests on.

Usage:
    python workflow/analysis/scripts/hypotheses.py add-question --file <hypotheses.json> --text ... \\
        --motivation ... --residual U1 --known F1 [--known F2] \\
        [--tried ...::<file>#<row>] [--absent ...] \\
        --needs probe --decides ... (--observation O3 --observations-file observations.json | --parent H1)
    python workflow/analysis/scripts/hypotheses.py add-hypothesis --file <hypotheses.json> --parent Q1 \\
        --claim ... --prediction ... --refutes-if ... --mechanism <mechanisms.md>#<row> --test ... [--test ...]
    python workflow/analysis/scripts/hypotheses.py add-test --file <hypotheses.json> --id H1 --test ...
    python workflow/analysis/scripts/hypotheses.py conclude --file <hypotheses.json> --id H1 \\
        --status confirmed --confidence 0.85 --observed ... --evidence <file>#<where>::<note> \\
        [--tool probe:name] [--drop-test T2::<reason>] [--fidelity-failed] [--not-zoomable]
    python workflow/analysis/scripts/hypotheses.py erratum --file <hypotheses.json> --id H1 --text ...
    python workflow/analysis/scripts/hypotheses.py close-question --file <hypotheses.json> --id Q6 \\
        --reason ...
    python workflow/analysis/scripts/hypotheses.py accept-unresolved --file <hypotheses.json> --id H24 \\
        --reason ...
    python workflow/analysis/scripts/hypotheses.py decide --file <hypotheses.json>
    python workflow/analysis/scripts/hypotheses.py synthesize --file <hypotheses.json> --summary ... \\
        --answer "Q1::<answer>" --rests-on H1 --unresolved H4 --confidence 0.8 \\
        --verdict "O1::explained" --observations-file observations.json
    python workflow/analysis/scripts/hypotheses.py render --file <hypotheses.json>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]

_dossier_spec = importlib.util.spec_from_file_location("analysis_dossier", Path(__file__).with_name("dossier.py"))
dossier = importlib.util.module_from_spec(_dossier_spec)
sys.modules[_dossier_spec.name] = dossier
_dossier_spec.loader.exec_module(dossier)

MAX_ROOTS = 10
MAX_DEPTH = 10
MAX_HYPOTHESES = 6
MAX_KNOWN = 5
MIN_COMPETING = 2
THRESHOLD = 0.8
UNEVIDENCED_CAP = 0.5
CONCLUSIONS = ("confirmed", "refuted", "inconclusive")
TOOL_KINDS = ("reader", "probe", "figure")
VERDICTS = ("explained", "unexplained", "expectation_met", "expectation_unmet")
_TUPLE_FIELDS = ("tests", "evidence", "tools", "dropped", "errata", "consistent_with")
_QUESTION_TUPLE_FIELDS = ("known", "tried", "absent")


@dataclass(frozen=True)
class Question:
    """Why something happened. Frozen at `add_question`. A root's `observation` names the
    `observations.json` entry it asks about. A child's `parent` is the hypothesis it goes deeper under.
    `closed_unanswered` is set only by `close_question`, never by `add_question`, and records why the
    hypothesis agent judged no further hypothesis would resolve the question.

    `residual` names the `dossier.md` row this question closes, `known` the facts it takes as settled,
    `tried` and `absent` what the available artifacts were already asked and what they turned out not
    to hold, `needs` the class of new observation it requires, and `decides` what its answer changes."""

    id: str
    text: str
    motivation: str
    observation: str | None = None
    parent: str | None = None
    closed_unanswered: str | None = None
    residual: str | None = None
    known: tuple[str, ...] = ()
    tried: tuple[str, ...] = ()
    absent: tuple[str, ...] = ()
    needs: str | None = None
    decides: str = ""


@dataclass(frozen=True)
class Hypothesis:
    """One competing answer to its parent question. `claim`, `prediction`, `refutes_if`, `mechanism`
    and `parent` never change after `add_hypothesis`, and `tests` only grows while the node is open.
    `accepted_unresolved` is set only by `accept_unresolved`, never by `conclude`, and records why the
    hypothesis agent judged no further evidence would move this hypothesis past `THRESHOLD`.

    `consistent_with` reconciles the claim with every fact its question named as settled, and
    `distinguishes` is the measurement that separates it from its siblings, with the direction, rough
    size and location it predicts there."""

    id: str
    parent: str
    claim: str
    prediction: str
    refutes_if: str
    mechanism: str
    tests: tuple[dict[str, str], ...]
    status: str = "open"
    confidence: float | None = None
    observed: str = ""
    evidence: tuple[dict[str, str], ...] = ()
    tools: tuple[dict[str, str], ...] = ()
    dropped: tuple[dict[str, str], ...] = ()
    capped: bool = False
    errata: tuple[str, ...] = ()
    accepted_unresolved: str | None = None
    consistent_with: tuple[dict[str, str], ...] = ()
    distinguishes: str = ""


Node = Question | Hypothesis


@dataclass(frozen=True)
class Conclusion:
    """What the whole tree says. `answers` covers every root question by id. `rests_on` and
    `unresolved` together name every hypothesis exactly once."""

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
    unanswered: tuple[str, ...] = field(default=())
    conclusion: str = "missing"


def load(path: Path) -> list[Node]:
    """Read the nodes of a tree. A missing file is an empty tree."""
    if not path.is_file():
        return []
    nodes: list[Node] = []
    for raw in json.loads(path.read_text())["nodes"]:
        fields = dict(raw)
        kind = fields.pop("kind")
        if kind == "question":
            nodes.append(Question(**{k: tuple(v) if k in _QUESTION_TUPLE_FIELDS else v for k, v in fields.items()}))
        else:
            nodes.append(Hypothesis(**{k: tuple(v) if k in _TUPLE_FIELDS else v for k, v in fields.items()}))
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
    """Write a tree, creating the directory. Each node records its `kind`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "nodes": [
            {"kind": "question" if isinstance(node, Question) else "hypothesis", **asdict(node)} for node in nodes
        ],
        "conclusion": None if conclusion is None else asdict(conclusion),
    }
    path.write_text(json.dumps(payload, indent=1))


def _find(nodes: list[Node], node_id: str) -> Node:
    for node in nodes:
        if node.id == node_id:
            return node
    raise KeyError(f"No node {node_id!r} in the tree.")


def _questions(nodes: list[Node]) -> list[Question]:
    return [node for node in nodes if isinstance(node, Question)]


def _hypotheses(nodes: list[Node]) -> list[Hypothesis]:
    return [node for node in nodes if isinstance(node, Hypothesis)]


def _normalised(text: str) -> str:
    """A prediction compared without regard to case or runs of whitespace, so a rewording is still a repeat."""
    return " ".join(text.split()).casefold()


def _answers_to(nodes: list[Node], question_id: str) -> list[Hypothesis]:
    return [node for node in _hypotheses(nodes) if node.parent == question_id]


def _root_ids(nodes: list[Node]) -> set[str]:
    return {node.id for node in _questions(nodes) if node.parent is None}


def question_depth(nodes: list[Node], node: Node) -> int:
    """How many questions lie on the path from the root down to `node`, `node` included if it is one."""
    level = 0
    while True:
        if isinstance(node, Question):
            level += 1
        if node.parent is None:
            return level
        node = _find(nodes, node.parent)


def question_status(nodes: list[Node], question_id: str) -> str:
    """`open` while any hypothesis under it is open or it has none, `answered` once one is confirmed at
    `THRESHOLD` and all are concluded, `unanswered` when all are concluded and none is."""
    answers = _answers_to(nodes, question_id)
    if not answers or any(node.status == "open" for node in answers):
        return "open"
    if any(node.status == "confirmed" and node.confidence >= THRESHOLD for node in answers):
        return "answered"
    return "unanswered"


def close_question(nodes: list[Node], question_id: str, reason: str) -> list[Node]:
    """
    Explicitly accept a question as unresolved, so it no longer blocks `converged`.

    Only the hypothesis agent calls this, and only after judging that no further hypothesis
    would resolve the question. The question's status stays `unanswered`, this only removes it
    from what `decide` requires before `converged`.

    Raises:
        ValueError: The node is a hypothesis, its question is not `unanswered`, it is already
            closed, or the reason is empty.
    """
    node = _find(nodes, question_id)
    if not isinstance(node, Question):
        raise ValueError(f"Node {question_id} is a hypothesis, which cannot be closed as a question.")
    if question_status(nodes, question_id) != "unanswered":
        raise ValueError(f"Question {question_id} is not unanswered, so there is nothing to close.")
    if node.closed_unanswered is not None:
        raise ValueError(f"Question {question_id} is already closed: {node.closed_unanswered!r}.")
    if not reason.strip():
        raise ValueError("Closing a question needs a non-empty reason.")
    closed = replace(node, closed_unanswered=reason)
    return [closed if item.id == question_id else item for item in nodes]


def root_observation(nodes: list[Node], node_id: str) -> str:
    """The observation the root question above `node_id` asks about."""
    node = _find(nodes, node_id)
    while node.parent is not None:
        node = _find(nodes, node.parent)
    return node.observation


def _pointer_exists(pointer: str, root: Path) -> bool:
    """A pointer is a file path, optionally followed by `#` and a line, key or note."""
    path = Path(pointer.split("#", 1)[0])
    return (path if path.is_absolute() else root / path).is_file()


def add_question(
    nodes: list[Node],
    *,
    text: str,
    motivation: str,
    observation: str | None = None,
    observations: list[dict[str, Any]] | None = None,
    parent: str | None = None,
    residual: str | None = None,
    known: list[str] | tuple[str, ...] = (),
    tried: list[str] | tuple[str, ...] = (),
    absent: list[str] | tuple[str, ...] = (),
    needs: str | None = None,
    decides: str = "",
    tree_dir: Path | None = None,
    root: Path = ROOT,
) -> list[Node]:
    """
    Add a question.

    A question reaches the tree only when it needs an observation that does not exist yet, so it
    cites the dossier residual it closes, the facts it takes as settled, and -- with a pointer at a
    file that exists -- what the available artifacts were already asked.

    Args:
        nodes (list[Node]): The tree so far.
        text (str): The question.
        motivation (str): The mechanism row or evidence that prompted it.
        observation (str | None): Required for a root, forbidden for a child.
        observations (list[dict] | None): The loaded `observations.json` entries a root is checked against.
        parent (str | None): A confirmed or inconclusive hypothesis this question goes deeper under.
        residual (str | None): The `U<n>` row of `dossier.md` this question closes.
        known (list[str] | tuple[str, ...]): The `F<n>` rows it takes as settled, at least one and at
            most `MAX_KNOWN`.
        tried (list[str] | tuple[str, ...]): `<what was asked>::<file>#<where>` entries.
        absent (list[str] | tuple[str, ...]): `<quantity>::<file>#<where>` entries, for a quantity
            looked for and not found. At least one `tried` or one `absent` is required.
        needs (str | None): The class of new observation, one of `dossier.NEEDS`, equal to the cited
            residual's `Would need`.
        decides (str): One line on what the answer changes.
        tree_dir (Path | None): The analysis directory holding `dossier.md`. Defaults to `root`.
        root (Path): The directory a relative pointer is resolved against.

    Returns:
        list[Node]: The tree with the question appended as the next `Q<n>`.

    Raises:
        ValueError: A field is empty, the roots or the depth are at their limit, a root cites no valid
            observation, a child cites one, the parent is not a confirmed or inconclusive hypothesis,
            the residual or a named fact is not in the dossier, no fact is named at all, more than
            `MAX_KNOWN` facts are named, a fact is named twice, neither `tried` nor `absent` is given,
            a pointer names a file that does not exist, `needs` is not one of `dossier.NEEDS`, or
            `needs` differs from the cited residual's `Would need`.
        KeyError: The parent does not exist.
    """
    for name, value in (("text", text), ("motivation", motivation), ("decides", decides)):
        if not value.strip():
            raise ValueError(f"A question needs a non-empty {name}.")
    facts, residuals = dossier.ids((tree_dir or root) / "dossier.md")
    if not residual or not residual.strip():
        raise ValueError(
            "A question needs the dossier residual it closes. Excavate first: a question whose answer "
            "the available artifacts already hold belongs in dossier.md as a fact, not on the tree."
        )
    if residual not in residuals:
        raise ValueError(f"No residual {residual!r} in dossier.md, which declares {sorted(residuals)}.")
    known = tuple(known)
    if not known:
        raise ValueError(
            "A question names at least one settled fact in --known: with none, the --consistent-with "
            "set equality holds between two empty sets and checks nothing. The residual's Bounded by "
            "facts are the place to start."
        )
    repeated = sorted({fact for fact in known if known.count(fact) > 1})
    if repeated:
        raise ValueError(f"A question names {repeated[0]!r} more than once. Cite each fact once.")
    if len(known) > MAX_KNOWN:
        raise ValueError(
            f"A question names at most {MAX_KNOWN} facts, not {len(known)}. One that needs more has "
            "not been narrowed."
        )
    for unknown in sorted(set(known) - facts):
        raise ValueError(f"No fact {unknown!r} in dossier.md, which declares {sorted(facts)}.")
    tried, absent = tuple(tried), tuple(absent)
    if not tried and not absent:
        raise ValueError(
            "A question carries at least one --tried or one --absent entry, so that it records what "
            "the available results were asked. Use Absent when the quantity is not recorded anywhere: "
            "the pointer then names where it was looked for."
        )
    for label, entries in (("tried", tried), ("absent", absent)):
        for entry in entries:
            name = dossier.pointer_file(entry)
            if not name:
                raise ValueError(f"A --{label} entry needs a <what>::<file>#<where> pointer, not {entry!r}.")
            path = Path(name)
            if not (path if path.is_absolute() else root / path).is_file():
                raise ValueError(f"A --{label} entry points at {name!r}, which does not exist.")
    if needs not in dossier.NEEDS:
        raise ValueError(f"A question's needs must be one of {dossier.NEEDS}, not {needs!r}.")
    row = dossier.residual((tree_dir or root) / "dossier.md", residual)
    if row is not None and row.would_need != needs:
        raise ValueError(
            f"{residual} says Would need: {row.would_need} but the question says --needs {needs}. "
            "If excavation misjudged the class, correct the dossier row first, otherwise ask for "
            "what the residual needs."
        )
    if parent is None:
        if len(_root_ids(nodes)) >= MAX_ROOTS:
            raise ValueError(f"The tree already holds {MAX_ROOTS} roots, which is the limit.")
        if not observation or not observation.strip():
            raise ValueError("A root question must cite the observation it asks about.")
        found = next((o for o in (observations or []) if o["id"] == observation), None)
        if found is None:
            raise ValueError(f"No observation {observation!r} in the observations given.")
        if found["source"] == "figure":
            raise ValueError(
                f"Observation {observation!r} is source=figure: no reader has confirmed it in the "
                "streams yet, so no root question can ask about it."
            )
    else:
        if observation is not None:
            raise ValueError("Only a root question cites an observation. A child asks about its root's.")
        above = _find(nodes, parent)
        if not isinstance(above, Hypothesis):
            raise ValueError(f"Node {parent} is a question. A child question goes under a concluded hypothesis.")
        if above.status not in ("confirmed", "inconclusive"):
            raise ValueError(
                f"Hypothesis {parent} is {above.status}. A child question goes under a confirmed or "
                "inconclusive one."
            )
        if question_depth(nodes, above) >= MAX_DEPTH:
            raise ValueError(f"Hypothesis {parent} already sits at question depth {MAX_DEPTH}, the limit.")
    question = Question(
        id=f"Q{len(_questions(nodes)) + 1}",
        text=text,
        motivation=motivation,
        observation=observation,
        parent=parent,
        residual=residual,
        known=known,
        tried=tried,
        absent=absent,
        needs=needs,
        decides=decides,
    )
    return [*nodes, question]


def add_hypothesis(
    nodes: list[Node],
    *,
    parent: str,
    claim: str,
    prediction: str,
    refutes_if: str,
    mechanism: str,
    tests: list[str],
    consistent_with: list[str] | tuple[str, ...] = (),
    distinguishes: str = "",
    root: Path = ROOT,
) -> list[Node]:
    """
    Add an open hypothesis under a question.

    Args:
        nodes (list[Node]): The tree so far.
        parent (str): The question this hypothesis answers.
        claim (str): What is believed to explain it.
        prediction (str): What the tests will show if the claim is true.
        refutes_if (str): What they will show if it is false.
        mechanism (str): `<mechanisms.md>#<row>`, the mechanism row the claim rests on. The file must exist.
        tests (list[str]): At least one test design, numbered `T1`, `T2`, ... in order.
        consistent_with (list[str] | tuple[str, ...]): `<F<n>>::<why the claim does not contradict it>`
            entries, covering exactly the facts the parent question names as settled.
        distinguishes (str): The measurement that separates this from its siblings, with the direction,
            rough size and location it predicts there.
        root (Path): What a relative `mechanism` path is resolved against.

    Returns:
        list[Node]: The tree with the hypothesis appended as the next `H<n>`.

    Raises:
        ValueError: A field or test is empty, the parent is not a question, the question already has
            `MAX_HYPOTHESES`, the mechanism pointer has no `#` row or names a missing file, a
            `consistent_with` entry has no fact id or no note, a fact is named twice, the entries do not
            equal the question's known facts, `distinguishes` is empty, or a sibling of any status already
            predicts the same up to case and whitespace.
        KeyError: The parent does not exist.
    """
    for name, value in (("claim", claim), ("prediction", prediction), ("refutes_if", refutes_if)):
        if not value.strip():
            raise ValueError(f"A hypothesis needs a non-empty {name}.")
    if not tests or any(not test.strip() for test in tests):
        raise ValueError("A hypothesis needs at least one non-empty test.")
    above = _find(nodes, parent)
    if not isinstance(above, Question):
        raise ValueError(f"Node {parent} is a hypothesis. A hypothesis answers a question.")
    if len(_answers_to(nodes, parent)) >= MAX_HYPOTHESES:
        raise ValueError(f"Question {parent} already has {MAX_HYPOTHESES} hypotheses, which is the limit.")
    if "#" not in mechanism:
        raise ValueError(f"The mechanism pointer {mechanism!r} must be <file>#<row>.")
    if not _pointer_exists(mechanism, root):
        raise ValueError(f"The mechanism pointer {mechanism!r} names a file that does not exist.")
    expected = set(above.known)
    pairs: list[dict[str, str]] = []
    for entry in consistent_with:
        fact, _, note = entry.partition("::")
        fact = fact.strip()
        if not fact:
            raise ValueError(f"A --consistent-with entry needs a fact id before '::', not {entry!r}.")
        if not note.strip():
            raise ValueError(
                f"A --consistent-with entry needs a note after '::' saying why the claim does not "
                f"contradict {fact!r}."
            )
        pairs.append({"fact": fact, "note": note.strip()})
    named = [pair["fact"] for pair in pairs]
    repeated = sorted({fact for fact in named if named.count(fact) > 1})
    if repeated:
        raise ValueError(f"A hypothesis names {repeated[0]} more than once in --consistent-with. Cite each fact once.")
    named = set(named)
    if named != expected:
        missing, extra = sorted(expected - named), sorted(named - expected)
        raise ValueError(
            f"A hypothesis reconciles with exactly the facts {sorted(expected)} its question named as "
            f"settled. Missing {missing}, unasked for {extra}."
        )
    if not distinguishes.strip():
        raise ValueError(
            "A hypothesis needs distinguishes: the measurement that separates it from its siblings, "
            "with the direction, rough size and location it predicts there."
        )
    for sibling in _answers_to(nodes, parent):
        if _normalised(sibling.distinguishes) == _normalised(distinguishes):
            raise ValueError(
                f"{sibling.id} already predicts exactly this: {sibling.distinguishes!r}. Siblings that "
                "predict the same thing for the same measurement cannot be told apart by any test. "
                "Predict a different direction, size or location, or drop the sibling."
            )
    node = Hypothesis(
        id=f"H{len(_hypotheses(nodes)) + 1}",
        parent=parent,
        claim=claim,
        prediction=prediction,
        refutes_if=refutes_if,
        mechanism=mechanism,
        tests=tuple({"id": f"T{i}", "test": test} for i, test in enumerate(tests, 1)),
        consistent_with=tuple(pairs),
        distinguishes=distinguishes,
    )
    return [*nodes, node]


def add_test(nodes: list[Node], node_id: str, test: str) -> list[Node]:
    """
    Append a test to an open hypothesis. Its prediction stays as it was frozen.

    Raises:
        ValueError: The node is a question or no longer open, or the test is empty.
    """
    node = _find(nodes, node_id)
    if not isinstance(node, Hypothesis):
        raise ValueError(f"Node {node_id} is a question. Only a hypothesis has tests.")
    if node.status != "open":
        raise ValueError(f"Hypothesis {node_id} is already {node.status}, so no test can be added.")
    if not test.strip():
        raise ValueError("A test needs a non-empty description.")
    grown = replace(node, tests=(*node.tests, {"id": f"T{len(node.tests) + 1}", "test": test}))
    return [grown if item.id == node_id else item for item in nodes]


def conclude(
    nodes: list[Node],
    node_id: str,
    *,
    status: str,
    confidence: float,
    observed: str,
    tree_dir: Path,
    evidence: list[dict[str, str]] | None = None,
    tools: list[dict[str, str]] | None = None,
    dropped: dict[str, str] | None = None,
    fidelity_ok: bool = True,
    zoomable: bool = True,
    root: Path = ROOT,
) -> list[Node]:
    """
    Conclude an open hypothesis.

    Args:
        nodes (list[Node]): The tree so far.
        node_id (str): The hypothesis to conclude. It must be open.
        status (str): One of `CONCLUSIONS`. Ignored when `fidelity_ok` is False.
        confidence (float): Confidence in the conclusion, between 0 and 1.
        observed (str): What the tests showed.
        tree_dir (Path): The directory holding `hypotheses.json`, under which `evidence/<H>/<T>.md` lives.
        evidence (list[dict]): `{"pointer": "<file>#<where>", "note": ...}` items. Each file must exist.
            A hypothesis with none is capped at `UNEVIDENCED_CAP`.
        tools (list[dict]): `{"kind": "reader" | "probe" | "figure", "name": ...}` items used.
        dropped (dict[str, str]): Test id to the reason it was not run. Every other test needs its file.
        fidelity_ok (bool): Whether the re-run behind this conclusion passed the fidelity gate.
        zoomable (bool): False when the evidence comes from a bundle that cannot be rerun.
        root (Path): What a relative evidence pointer is resolved against.

    Returns:
        list[Node]: The tree with the hypothesis concluded, `invalid` when the fidelity gate failed.

    Raises:
        ValueError: The node is a question or not open, its question has fewer than `MIN_COMPETING`
            hypotheses, the status or a tool kind is unknown, the confidence is outside 0 to 1, a test
            has neither an evidence file nor a dropped reason, a dropped test is unknown or has no reason,
            an evidence pointer names a missing file, or a non-reader tool is used when not zoomable.
    """
    node = _find(nodes, node_id)
    if not isinstance(node, Hypothesis):
        raise ValueError(f"Node {node_id} is a question. A question's status follows from its hypotheses.")
    if node.status != "open":
        raise ValueError(f"Node {node_id} is already {node.status}, and its conclusion cannot be rewritten.")
    rivals = len(_answers_to(nodes, node.parent))
    if rivals < MIN_COMPETING:
        raise ValueError(
            f"Question {node.parent} has {rivals} hypothesis. Add a competing one before concluding any."
        )
    if status not in CONCLUSIONS:
        raise ValueError(f"Status must be one of {CONCLUSIONS}, not {status!r}.")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"Confidence must be between 0 and 1, not {confidence}.")
    evidence = evidence or []
    tools = tools or []
    dropped = dropped or {}
    for item in tools:
        if item.get("kind") not in TOOL_KINDS:
            raise ValueError(f"A tool kind must be one of {TOOL_KINDS}, not {item.get('kind')!r}.")
    if not zoomable and any(item.get("kind") != "reader" for item in tools):
        raise ValueError(
            "This node's evidence comes from a bundle that cannot be rerun (source is not sim), "
            "so only reader tools are allowed."
        )
    test_ids = [test["id"] for test in node.tests]
    unknown = sorted(set(dropped) - set(test_ids))
    if unknown:
        raise ValueError(f"Hypothesis {node_id} has no tests {unknown} to drop.")
    silent = sorted(tid for tid, reason in dropped.items() if not reason.strip())
    if silent:
        raise ValueError(f"Dropped tests {silent} need a reason.")
    unrun = [
        tid for tid in test_ids if tid not in dropped and not (tree_dir / "evidence" / node_id / f"{tid}.md").is_file()
    ]
    if unrun:
        raise ValueError(
            f"Tests {unrun} have no evidence file under {tree_dir / 'evidence' / node_id} and were not "
            "dropped with a reason."
        )
    missing = [item["pointer"] for item in evidence if not _pointer_exists(item["pointer"], root)]
    if missing:
        raise ValueError(f"Evidence points at files that do not exist: {missing}.")
    done = replace(
        node,
        status=status if fidelity_ok else "invalid",
        confidence=min(confidence, UNEVIDENCED_CAP) if not evidence else confidence,
        observed=observed,
        evidence=tuple(evidence),
        tools=tuple(tools),
        dropped=tuple({"test": tid, "reason": reason} for tid, reason in dropped.items()),
        capped=not evidence and confidence > UNEVIDENCED_CAP,
    )
    return [done if item.id == node_id else item for item in nodes]


def erratum(nodes: list[Node], node_id: str, text: str) -> list[Node]:
    """
    Append a correction to a concluded hypothesis. The conclusion itself stays as written.

    Raises:
        ValueError: The node is a question or still open, or the text is empty.
    """
    node = _find(nodes, node_id)
    if not isinstance(node, Hypothesis):
        raise ValueError(f"Node {node_id} is a question, which has no conclusion to correct.")
    if node.status == "open":
        raise ValueError(f"Node {node_id} is still open, so there is no conclusion to correct.")
    if not text.strip():
        raise ValueError("An erratum needs text.")
    return [replace(item, errata=(*item.errata, text)) if item.id == node_id else item for item in nodes]


def _weak(node: Hypothesis) -> bool:
    """Whether a concluded hypothesis is too weak for the tree to count it as understood."""
    return node.status not in ("open", "invalid") and (node.status == "inconclusive" or node.confidence < THRESHOLD)


def accept_unresolved(nodes: list[Node], hypothesis_id: str, reason: str) -> list[Node]:
    """
    Explicitly accept a concluded, weak hypothesis as permanently unresolved, so it no longer
    blocks `converged`.

    Only the hypothesis agent calls this, and only after judging that no further evidence would
    move this hypothesis to or past `THRESHOLD`. Its status and confidence stay exactly as
    concluded, so `synthesize` still requires it in `unresolved`. This only removes it from what
    `decide` requires before `converged`.

    Raises:
        ValueError: The node is a question, it is not weak (open, invalid, or already at or above
            `THRESHOLD`), it is already accepted, or the reason is empty.
    """
    node = _find(nodes, hypothesis_id)
    if not isinstance(node, Hypothesis):
        raise ValueError(f"Node {hypothesis_id} is a question, which has no confidence to accept as weak.")
    if not _weak(node):
        raise ValueError(f"Hypothesis {hypothesis_id} is not weak, so there is nothing to accept.")
    if node.accepted_unresolved is not None:
        raise ValueError(f"Hypothesis {hypothesis_id} is already accepted: {node.accepted_unresolved!r}.")
    if not reason.strip():
        raise ValueError("Accepting a hypothesis as unresolved needs a non-empty reason.")
    accepted = replace(node, accepted_unresolved=reason)
    return [accepted if item.id == hypothesis_id else item for item in nodes]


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
        nodes (list[Node]): The tree. No hypothesis may be open or invalid.
        summary (str): What the analysis established, in a few sentences.
        answers (list[dict]): `{"question": <root question id>, "answer": ...}`, one per root question.
        rests_on (list[str]): Ids of the hypotheses the answers rest on.
        unresolved (list[str]): Ids of the hypotheses they do not rest on. Every weak one must be here.
        confidence (float): Confidence in the whole conclusion, capped at the lowest among `rests_on`.
        verdicts (list[dict]): `{"observation": <id>, "verdict": <one of VERDICTS>}`, one per observation.
        observation_ids (list[str]): Every observation's id, so a missing or repeated verdict is caught.

    Returns:
        Conclusion: The conclusion, with `capped` set when the confidence was lowered.

    Raises:
        ValueError: There is no hypothesis, one is open or invalid, the summary or an answer is empty,
            the answers do not cover each root question exactly once, the two lists overlap, miss a
            hypothesis or name anything else, a weak hypothesis is in `rests_on`, or a verdict is bad.
    """
    hypotheses = _hypotheses(nodes)
    if not hypotheses:
        raise ValueError("There is nothing to conclude from a tree with no hypothesis.")
    stuck = [node.id for node in hypotheses if node.status in ("open", "invalid")]
    if stuck:
        raise ValueError(f"Hypotheses {stuck} are open or invalid, so the tree is not ready for a conclusion.")
    if not summary.strip() or not answers or any(not a.get("answer", "").strip() for a in answers):
        raise ValueError("A conclusion needs a summary and a non-empty answer for each root question.")
    roots = _root_ids(nodes)
    asked = [a.get("question", "") for a in answers]
    if len(asked) != len(set(asked)) or set(asked) != roots:
        raise ValueError(f"The answers must answer each root question exactly once by id: {sorted(roots)}.")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"Confidence must be between 0 and 1, not {confidence}.")
    ids = {node.id for node in hypotheses}
    named = [*rests_on, *unresolved]
    if set(named) - ids:
        raise ValueError(f"Unknown hypotheses {sorted(set(named) - ids)}.")
    if len(named) != len(set(named)) or set(named) != ids:
        raise ValueError(
            f"rests_on and unresolved must name every hypothesis exactly once, missing {sorted(ids - set(named))}."
        )
    weak = [node.id for node in hypotheses if _weak(node) and node.id in rests_on]
    if weak:
        raise ValueError(f"Hypotheses {weak} are inconclusive or below {THRESHOLD}, so they belong in unresolved.")
    if not rests_on:
        raise ValueError("A conclusion must rest on at least one hypothesis.")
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
    """Whether anything could still be added: a root question, a hypothesis, or a child question."""
    if len(_root_ids(nodes)) < MAX_ROOTS:
        return True
    if any(len(_answers_to(nodes, q.id)) < MAX_HYPOTHESES for q in _questions(nodes)):
        return True
    return any(
        node.status in ("confirmed", "inconclusive") and question_depth(nodes, node) < MAX_DEPTH
        for node in _hypotheses(nodes)
    )


def decide(nodes: list[Node], conclusion: Conclusion | None = None) -> Decision:
    """
    Decide whether the tree may grow or conclude further.

    Returns:
        Decision: `kind` is "invalid" when a re-run failed the fidelity gate, "converged" when nothing is
            open, no hypothesis is weak and unaccepted, and every question is answered or has been
            explicitly closed as unresolved, "cap" when nothing more can be added and the tree has not
            converged, and "continue" otherwise. `invalid` and `cap` are mechanical. `converged` is a
            judgment that belongs to the hypothesis agent. `conclusion` is "missing", "stale" when the
            tree changed under it, or "current".
    """
    hypotheses = _hypotheses(nodes)
    questions = _questions(nodes)
    status = {q.id: question_status(nodes, q.id) for q in questions}
    open_ids = (
        *(node.id for node in hypotheses if node.status == "open"),
        *(qid for qid, s in status.items() if s == "open"),
    )
    low = tuple(
        node.id for node in hypotheses if _weak(node) and not node.accepted_unresolved
    )
    unanswered = tuple(
        qid for qid, s in status.items() if s == "unanswered" and not _find(nodes, qid).closed_unanswered
    )
    broken = [node.id for node in hypotheses if node.status == "invalid"]
    if conclusion is None:
        state = "missing"
    else:
        covers = {*conclusion.rests_on, *conclusion.unresolved} == {node.id for node in hypotheses}
        answers = {a["question"] for a in conclusion.answers} == _root_ids(nodes)
        state = "current" if covers and answers else "stale"
    if broken:
        return Decision(
            False,
            f"Hypotheses {broken} re-ran as a different run than their row, so their numbers are invalid.",
            "invalid",
            conclusion=state,
        )
    if hypotheses and not open_ids and not low and not unanswered:
        return Decision(
            False,
            f"All {len(hypotheses)} hypotheses are concluded at or above {THRESHOLD} or accepted as "
            "unresolved, and every question is answered or closed as unresolved.",
            "converged",
            conclusion=state,
        )
    if not open_ids and not _can_grow(nodes):
        return Decision(
            False,
            f"The tree is full. {len(low)} hypotheses are below {THRESHOLD} and {len(unanswered)} questions are "
            "unanswered.",
            "cap",
            open_ids,
            low,
            unanswered,
            state,
        )
    return Decision(
        True,
        f"{len(open_ids)} open, {len(low)} below {THRESHOLD}, {len(unanswered)} unanswered.",
        "continue",
        open_ids,
        low,
        unanswered,
        state,
    )


def render(nodes: list[Node], conclusion: Conclusion | None = None) -> str:
    """Return the tree as an outline that alternates questions and hypotheses, then the conclusion.

    Each node's first line is fixed and carries the fields the outline has always shown. Under it,
    one indented `- <field>: <value>` line per non-empty field: a question's `residual`, `known`,
    `needs`, `decides`, and each `tried` and `absent` entry; a hypothesis's `distinguishes` and the
    fact ids it is `consistent with`. A tree whose nodes carry none of these renders exactly as it
    did before they existed.
    """
    children: dict[str | None, list[Node]] = {}
    for node in nodes:
        children.setdefault(node.parent, []).append(node)
    lines: list[str] = []

    def walk(parent: str | None, level: int) -> None:
        for node in children.get(parent, []):
            pad = "  " * level
            if isinstance(node, Question):
                tag = f" <- {node.observation}" if node.observation else ""
                status = question_status(nodes, node.id)
                closed = f" [closed: {node.closed_unanswered}]" if node.closed_unanswered else ""
                lines.append(f"{pad}{node.id}{tag} {status}{closed}: {node.text}")
                for label, value in (
                    ("residual", node.residual),
                    ("known", ", ".join(node.known)),
                    ("needs", node.needs),
                    ("decides", node.decides),
                ):
                    if value:
                        lines.append(f"{pad}  - {label}: {value}")
                for label, entries in (("tried", node.tried), ("absent", node.absent)):
                    lines.extend(f"{pad}  - {label}: {entry}" for entry in entries)
            else:
                score = "-" if node.confidence is None else f"{node.confidence:.2f}"
                flag = " (capped: no evidence)" if node.capped else ""
                note = f" [{len(node.errata)} erratum]" if node.errata else ""
                accepted = f" [accepted: {node.accepted_unresolved}]" if node.accepted_unresolved else ""
                tests = ",".join(test["id"] for test in node.tests)
                lines.append(
                    f"{pad}{node.id} {node.status} {score}{flag}{note}{accepted} [{node.mechanism}] "
                    f"({tests}): {node.claim}"
                )
                if node.distinguishes:
                    lines.append(f"{pad}  - distinguishes: {node.distinguishes}")
                if node.consistent_with:
                    facts = ", ".join(pair["fact"] for pair in node.consistent_with)
                    lines.append(f"{pad}  - consistent with: {facts}")
            walk(node.id, level + 1)

    walk(None, 0)
    if conclusion is not None:
        flag = " (capped by the weakest hypothesis it rests on)" if conclusion.capped else ""
        lines.append(f"CONCLUSION {conclusion.confidence:.2f}{flag}: {conclusion.summary}")
        lines.extend(f"  {a['question']}: {a['answer']}" for a in conclusion.answers)
        lines.append(f"  rests on: {', '.join(conclusion.rests_on)}")
        lines.append(f"  unresolved: {', '.join(conclusion.unresolved) or 'none'}")
        if conclusion.verdicts:
            lines.append("  verdicts: " + ", ".join(f"{v['observation']}={v['verdict']}" for v in conclusion.verdicts))
    return "\n".join(lines)


def _tools(items: list[str]) -> list[dict[str, str]]:
    """Split `<kind>:<name>` items."""
    return [dict(zip(("kind", "name"), item.partition(":")[::2])) for item in items]


def _split(items: list[str], first: str, second: str) -> list[dict[str, str]]:
    """Split `<first>::<second>` items. A missing second half is empty."""
    return [dict(zip((first, second), [*item.split("::", 1), ""])) for item in items]


def _dropped(items: list[str]) -> dict[str, str]:
    """`<test id>::<reason>` items, as a dict.

    Raises:
        ValueError: The same test id was given more than once, named in the message, rather than
            a dict comprehension silently keeping only the last reason and discarding the rest.
    """
    result: dict[str, str] = {}
    for parsed in _split(items, "test", "reason"):
        test_id = parsed["test"]
        if test_id in result:
            raise ValueError(f"--drop-test was given twice for {test_id!r}.")
        result[test_id] = parsed["reason"]
    return result


def _observations(path: Path | None) -> list[dict[str, Any]]:
    return [] if path is None else json.loads(path.read_text())["observations"]


def main(argv: list[str] | None = None) -> int:
    """Run one subcommand on a tree file. `decide` exits 0 to continue and 1 to stop."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    names = (
        "add-question", "add-hypothesis", "add-test", "conclude", "erratum", "close-question",
        "accept-unresolved", "decide", "synthesize", "render",
    )
    for name in names:
        sub.add_parser(name).add_argument("--file", type=Path, required=True)
    asker = sub.choices["add-question"]
    asker.add_argument("--text", required=True)
    asker.add_argument("--motivation", required=True)
    asker.add_argument("--parent")
    asker.add_argument("--observation")
    asker.add_argument("--observations-file", type=Path)
    asker.add_argument("--residual", required=True, help="the U<n> row of dossier.md this question closes")
    asker.add_argument(
        "--known", action="append", default=[],
        help=f"F<n> row, repeatable, at least one and at most {MAX_KNOWN}",
    )
    asker.add_argument("--tried", action="append", default=[], help="<what was asked>::<file>#<where>, repeatable")
    asker.add_argument("--absent", action="append", default=[], help="<quantity>::<file>#<where>, repeatable")
    asker.add_argument(
        "--needs", required=True, choices=dossier.NEEDS,
        help="the class of new observation; must equal the cited residual's Would need",
    )
    asker.add_argument("--decides", required=True, help="one line: what the answer changes")
    proposer = sub.choices["add-hypothesis"]
    for flag in ("parent", "claim", "prediction", "refutes-if", "mechanism"):
        proposer.add_argument(f"--{flag}", required=True)
    proposer.add_argument("--test", action="append", default=[], help="repeatable, at least one")
    proposer.add_argument(
        "--consistent-with", action="append", default=[],
        help="<F<n>>::<why this claim does not contradict it>, repeatable; must cover the question's --known",
    )
    proposer.add_argument(
        "--distinguishes", required=True,
        help="the measurement that separates this from its siblings, with direction, size and location",
    )
    tester = sub.choices["add-test"]
    tester.add_argument("--id", required=True)
    tester.add_argument("--test", required=True)
    ender = sub.choices["conclude"]
    ender.add_argument("--id", required=True)
    ender.add_argument("--status", required=True, choices=CONCLUSIONS)
    ender.add_argument("--confidence", type=float, required=True)
    ender.add_argument("--observed", required=True)
    ender.add_argument("--evidence", action="append", default=[], help="<file>#<where>[::<note>], repeatable")
    ender.add_argument("--tool", action="append", default=[], help="<kind>:<name>, repeatable")
    ender.add_argument("--drop-test", action="append", default=[], help="<test id>::<reason>, repeatable")
    ender.add_argument("--fidelity-failed", action="store_true")
    ender.add_argument("--not-zoomable", action="store_true")
    fixer = sub.choices["erratum"]
    fixer.add_argument("--id", required=True)
    fixer.add_argument("--text", required=True)
    shutter = sub.choices["close-question"]
    shutter.add_argument("--id", required=True)
    shutter.add_argument("--reason", required=True)
    accepter = sub.choices["accept-unresolved"]
    accepter.add_argument("--id", required=True)
    accepter.add_argument("--reason", required=True)
    closer = sub.choices["synthesize"]
    closer.add_argument("--summary", required=True)
    closer.add_argument("--answer", action="append", default=[], help="<root question id>::<answer>, repeatable")
    closer.add_argument("--rests-on", action="append", default=[])
    closer.add_argument("--unresolved", action="append", default=[])
    closer.add_argument("--confidence", type=float, required=True)
    closer.add_argument("--verdict", action="append", default=[], help="<observation_id>::<verdict>, repeatable")
    closer.add_argument("--observations-file", type=Path, required=True)
    args = parser.parse_args(argv)

    nodes = load(args.file)
    conclusion = load_conclusion(args.file)
    if args.command == "add-question":
        nodes = add_question(
            nodes,
            text=args.text,
            motivation=args.motivation,
            observation=args.observation,
            observations=_observations(args.observations_file),
            parent=args.parent,
            residual=args.residual,
            known=args.known,
            tried=args.tried,
            absent=args.absent,
            needs=args.needs,
            decides=args.decides,
            tree_dir=args.file.parent,
        )
        save(args.file, nodes, conclusion)
        print(nodes[-1].id)
        return 0
    if args.command == "add-hypothesis":
        nodes = add_hypothesis(
            nodes,
            parent=args.parent,
            claim=args.claim,
            prediction=args.prediction,
            refutes_if=args.refutes_if,
            mechanism=args.mechanism,
            tests=args.test,
            consistent_with=args.consistent_with,
            distinguishes=args.distinguishes,
        )
        save(args.file, nodes, conclusion)
        print(nodes[-1].id)
        return 0
    if args.command == "add-test":
        nodes = add_test(nodes, args.id, args.test)
        save(args.file, nodes, conclusion)
        print(_find(nodes, args.id).tests[-1]["id"])
        return 0
    if args.command == "conclude":
        nodes = conclude(
            nodes,
            args.id,
            status=args.status,
            confidence=args.confidence,
            observed=args.observed,
            tree_dir=args.file.parent,
            evidence=_split(args.evidence, "pointer", "note"),
            tools=_tools(args.tool),
            dropped=_dropped(args.drop_test),
            fidelity_ok=not args.fidelity_failed,
            zoomable=not args.not_zoomable,
        )
        save(args.file, nodes, conclusion)
        print(_find(nodes, args.id).status)
        return 0
    if args.command == "erratum":
        save(args.file, erratum(nodes, args.id, args.text), conclusion)
        return 0
    if args.command == "close-question":
        nodes = close_question(nodes, args.id, args.reason)
        save(args.file, nodes, conclusion)
        print(_find(nodes, args.id).closed_unanswered)
        return 0
    if args.command == "accept-unresolved":
        nodes = accept_unresolved(nodes, args.id, args.reason)
        save(args.file, nodes, conclusion)
        print(_find(nodes, args.id).accepted_unresolved)
        return 0
    if args.command == "synthesize":
        conclusion = synthesize(
            nodes,
            summary=args.summary,
            answers=_split(args.answer, "question", "answer"),
            rests_on=args.rests_on,
            unresolved=args.unresolved,
            confidence=args.confidence,
            verdicts=_split(args.verdict, "observation", "verdict"),
            observation_ids=[o["id"] for o in _observations(args.observations_file)],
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
        "unanswered": list(decision.unanswered),
        "conclusion": decision.conclusion,
    }
    print(json.dumps(payload, indent=2))
    return 0 if decision.proceed else 1


if __name__ == "__main__":
    sys.exit(main())
