"""The registry of dev workspaces is a text file that people read and a tool parses strictly."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import registry  # noqa: E402

SHA = "a" * 40
SHA_B = "b" * 40
T0 = "2026-11-18T10:00:00+00:00"
T1 = "2026-11-18T11:30:00+00:00"


def entry(name: str, parent: str = "root", **kw) -> registry.Entry:
    fields = {
        "branch": f"ws/{name}",
        "path": f"{registry.WORKSPACES_REL}/{name}",
        "status": "active",
        "created": T0,
        "last_used": T0,
        "forked_at": SHA,
        "why": "try a different admission rule",
    }
    return registry.Entry(name=name, parent=parent, **{**fields, **kw})


def reg(*entries: registry.Entry, max_live: int = 8) -> registry.Registry:
    return registry.Registry(max_live=max_live, entries=tuple(entries))


def test_an_empty_registry_renders_its_header_and_round_trips():
    text = registry.render(registry.Registry())
    assert text == "# Workspaces\nmax_live: 8\n"
    assert registry.parse(text) == registry.Registry()


def test_one_entry_renders_the_layout_a_person_reads():
    only = entry("alpha", notes=(f"{T1} moved the gate",), auto="2 commits, srl/a.py")
    assert registry.render(reg(only)) == (
        "# Workspaces\n"
        "max_live: 8\n"
        "\n"
        "## alpha\n"
        "- parent: root\n"
        "- branch: ws/alpha\n"
        "- path: workflow/_shared/workspaces/alpha\n"
        "- status: active\n"
        f"- created: {T0}\n"
        f"- last_used: {T0}\n"
        f"- forked_at: {SHA}\n"
        "- frozen_head:\n"
        "- closed_at:\n"
        "- result:\n"
        "- why: try a different admission rule\n"
        "\n"
        "### Changes relative to the parent\n"
        f"- {T1} moved the gate\n"
        "<!-- auto -->\n"
        "2 commits, srl/a.py\n"
    )


def test_a_registry_with_several_entries_round_trips_both_ways():
    parent = entry("alpha", frozen_head=SHA_B)
    child = entry("beta", parent="alpha", forked_at=SHA_B, notes=("one", "two"), auto="line 1\nline 2")
    done = entry("gamma", status="merged", closed_at=T1, result=SHA_B)
    original = reg(parent, child, done, max_live=3)
    text = registry.render(original)
    assert registry.parse(text) == original
    assert registry.render(registry.parse(text)) == text


def test_only_a_newline_ends_a_line_so_other_separators_round_trip():
    odd = entry("alpha", why="a\rb", notes=("c\x0cd",), auto="e\x0bf g\r\nh")
    assert registry.parse(registry.render(reg(odd))) == reg(odd)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("# Workspaces\n", "max_live"),
        ("# Workspaces\nmax_live: 8\nmax_live: 9\n", "max_live"),
        ("# Workspaces\nmax_live: many\n", "max_live"),
        ("# Workspaces\nmax_live: 8\n\n## a\n- colour: red\n", "colour"),
        ("# Workspaces\nmax_live: 8\n\n## a\nstray text\n", "Line 5"),
        ("# Workspaces\nmax_live: 8\n\n## a\n- parent: root\n- parent: root\n", "twice"),
        (
            "# Workspaces\nmax_live: 8\n\n## a\n- parent: root\n\n### Changes relative to the parent\n<!-- auto -->\n",
            "branch",
        ),
        ("# Workspaces\nmax_live: 8\n\n## a\n- parent: root\n", "missing"),
    ],
)
def test_parse_refuses_text_that_render_would_not_write(text, message):
    with pytest.raises(registry.RegistryError, match=message):
        registry.parse(text)


def test_parse_refuses_a_note_line_that_is_not_a_list_item():
    text = registry.render(reg(entry("a"))).replace(
        "### Changes relative to the parent\n", "### Changes relative to the parent\nhello\n"
    )
    with pytest.raises(registry.RegistryError, match="hello"):
        registry.parse(text)


@pytest.mark.parametrize(
    "bad",
    [
        entry("a", why="two\nlines"),
        entry("a", why=" padded"),
        entry("a", notes=("two\nlines",)),
        entry("a", notes=("",)),
        entry("a", auto="fine\n## looks like an entry"),
    ],
)
def test_render_refuses_what_parse_could_not_read_back(bad):
    with pytest.raises(registry.RegistryError):
        registry.render(reg(bad))


def test_a_healthy_registry_has_no_problems():
    parent = entry("alpha", frozen_head=SHA_B)
    child = entry("beta", parent="alpha", forked_at=SHA_B)
    assert registry.problems(reg(parent, child)) == []


@pytest.mark.parametrize(
    ("registry_under_test", "fragment"),
    [
        (reg(entry("a"), entry("a")), "more than once"),
        (reg(entry("Bad Name")), "name"),
        (reg(entry("root")), "reserved"),
        (reg(entry("replay")), "reserved"),
        (reg(entry("-leading")), "name"),
        (reg(entry("a", parent="nope")), "not registered"),
        (reg(entry("a", parent="a")), "own parent"),
        (reg(entry("a", parent="b", frozen_head=SHA), entry("b", parent="a", frozen_head=SHA)), "loops"),
        (reg(entry("a", branch="ws/other")), "branch"),
        (reg(entry("a", path="elsewhere/a")), "path"),
        (reg(entry("a", status="merged")), "closed_at"),
        (reg(entry("a", status="done", closed_at=T1, result=SHA)), "status"),
        (reg(entry("a", result=SHA)), "closed_at"),
        (reg(entry("a", created="yesterday")), "created"),
        (reg(entry("a", forked_at="abc")), "forked_at"),
        (reg(entry("a", why="")), "why"),
        (reg(entry("a", frozen_head=SHA)), "frozen_head"),
        (reg(entry("a"), entry("b", parent="a")), "frozen_head"),
        (reg(entry("a", status="merged", closed_at=T1, result=SHA), entry("b", parent="a")), "closed parent"),
        (reg(entry("a"), max_live=0), "max_live"),
    ],
)
def test_problems_names_each_broken_invariant(registry_under_test, fragment):
    found = registry.problems(registry_under_test)
    assert any(fragment in problem for problem in found), found


def test_name_problem_accepts_lowercase_words_joined_by_hyphens():
    assert registry.name_problem("fast-admission-2") is None
    assert registry.name_problem("root") is not None
    assert registry.name_problem("") is not None


def test_queries_ignore_closed_workspaces():
    parent = entry("alpha")
    gone = entry("beta", parent="alpha", status="discarded", closed_at=T1, result=SHA)
    both = reg(parent, gone)
    assert [e.name for e in registry.live(both)] == ["alpha"]
    assert registry.children(both, "alpha") == []
    assert [e.name for e in registry.children(both, "alpha", live_only=False)] == ["beta"]
    assert not registry.is_frozen(both, "alpha")
    assert registry.get(both, "beta") == gone
    assert registry.get(both, "missing") is None


def test_adding_a_child_of_root_freezes_nothing():
    after = registry.adding(reg(), entry("alpha"))
    assert [e.name for e in after.entries] == ["alpha"]
    assert not registry.is_frozen(after, "alpha")


def test_adding_a_child_freezes_its_parent_at_the_fork_point():
    base = registry.adding(reg(), entry("alpha"))
    after = registry.adding(base, entry("beta", parent="alpha", forked_at=SHA_B))
    assert registry.get(after, "alpha").frozen_head == SHA_B
    assert registry.is_frozen(after, "alpha")


def test_a_second_child_leaves_the_first_freeze_alone():
    base = registry.adding(reg(), entry("alpha"))
    first = registry.adding(base, entry("beta", parent="alpha", forked_at=SHA_B))
    second = registry.adding(first, entry("gamma", parent="alpha", forked_at=SHA_B))
    assert registry.get(second, "alpha").frozen_head == SHA_B
    assert len(registry.children(second, "alpha")) == 2


@pytest.mark.parametrize(
    "bad",
    [entry("alpha"), entry("new", parent="nope"), entry("Bad Name")],
)
def test_adding_refuses_what_would_break_an_invariant(bad):
    with pytest.raises(registry.RegistryError):
        registry.adding(reg(entry("alpha")), bad)


def test_adding_under_a_closed_parent_is_refused():
    closed = entry("alpha", status="merged", closed_at=T1, result=SHA)
    with pytest.raises(registry.RegistryError, match="closed parent"):
        registry.adding(reg(closed), entry("beta", parent="alpha"))


def test_touched_and_noted_update_one_entry():
    base = reg(entry("alpha"), entry("beta"))
    touched = registry.touched(base, "alpha", T1)
    assert registry.get(touched, "alpha").last_used == T1
    assert registry.get(touched, "beta").last_used == T0
    noted = registry.noted(touched, "alpha", "moved the gate", T1)
    assert registry.get(noted, "alpha").notes == (f"{T1} moved the gate",)


@pytest.mark.parametrize("call", ["touched", "noted"])
def test_updating_an_unknown_workspace_is_refused(call):
    args = ("ghost", T1) if call == "touched" else ("ghost", "text", T1)
    with pytest.raises(registry.RegistryError, match="ghost"):
        getattr(registry, call)(reg(entry("alpha")), *args)


@pytest.mark.parametrize(("text", "when"), [("two\nlines", T1), ("fine", "late\nnight"), ("", T1)])
def test_noted_refuses_a_note_that_render_could_not_write(text, when):
    with pytest.raises(registry.RegistryError):
        registry.noted(reg(entry("alpha")), "alpha", text, when)


def test_entries_are_immutable_values():
    only = entry("alpha")
    with pytest.raises(AttributeError):
        only.name = "other"  # type: ignore[misc]
    assert replace(only, why="x").why == "x" and only.why != "x"
