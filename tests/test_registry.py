"""The registry of dev workspaces is a text file that people read and a tool parses strictly."""

from __future__ import annotations

import io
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


def read_back(text: str) -> str:
    """Return `text` as a default text-mode read gives it, where `\\r` and `\\r\\n` become a newline."""
    return io.TextIOWrapper(io.BytesIO(text.encode()), encoding="utf-8").read()


# Every boundary `str.splitlines` knows. A reader that splits lines this way would see a break in each of them.
LINE_BREAKS = "\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"

UNWRITABLE = [
    pytest.param(entry("a", why="x\ny"), id="why-newline"),
    pytest.param(entry("a", why=" x"), id="why-leading-space"),
    pytest.param(entry("a", why="x "), id="why-trailing-space"),
    pytest.param(entry("a", status="merged", closed_at=T1, result="\n"), id="result-newline"),
    pytest.param(entry("a", status="merged", closed_at=T1, result=" "), id="result-space"),
    pytest.param(entry("a", created="x\ny"), id="created-newline"),
    pytest.param(entry("a\nb"), id="name-newline"),
    pytest.param(entry("a", notes=("x\ny",)), id="note-newline"),
    pytest.param(entry("a", notes=("",)), id="note-empty"),
    pytest.param(entry("a", notes=(" x",)), id="note-padded"),
    pytest.param(entry("a", auto="\nx"), id="auto-leading-newline"),
    pytest.param(entry("a", auto="x\n"), id="auto-trailing-newline"),
    pytest.param(entry("a", auto="## h"), id="auto-heading"),
    pytest.param(entry("a", auto="x\n## h"), id="auto-later-heading"),
    pytest.param(entry("a", auto="x\n<!-- auto -->"), id="auto-marker"),
    *[pytest.param(entry("a", why=f"x{ch}y"), id=f"why-{ord(ch):#x}") for ch in LINE_BREAKS],
    *[pytest.param(entry("a", notes=(f"x{ch}y",)), id=f"note-{ord(ch):#x}") for ch in LINE_BREAKS],
    *[pytest.param(entry("a", auto=f"x{ch}y"), id=f"auto-{ord(ch):#x}") for ch in LINE_BREAKS if ch != "\n"],
]

WRITABLE = [
    pytest.param(reg(), id="empty"),
    pytest.param(reg(entry("alpha")), id="one"),
    pytest.param(reg(entry("alpha", frozen_head=SHA_B), entry("beta", parent="alpha", forked_at=SHA_B)), id="frozen"),
    pytest.param(
        reg(
            entry("alpha", status="merged", closed_at=T1, result=SHA_B),
            entry("beta", parent="alpha", status="discarded", closed_at=T1, result=SHA),
        ),
        id="closed",
    ),
    pytest.param(
        reg(entry("alpha", notes=("a - b", "- c", "## d", "<!-- auto -->"))), id="notes-that-look-like-markup"
    ),
    pytest.param(reg(entry("alpha", why="tab\tinside \u200b and \u4e2d"), max_live=1), id="inner-characters"),
    pytest.param(reg(entry("a", auto="one\n\n  two  "), entry("b"), entry("c", auto="three")), id="auto-blocks"),
]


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


@pytest.mark.parametrize("original", WRITABLE)
def test_a_registry_without_problems_is_read_back_equal(original):
    text = registry.render(original)
    assert registry.problems(original) == []
    assert registry.parse(text) == original
    assert registry.parse(read_back(text)) == original


@pytest.mark.parametrize("bad", UNWRITABLE)
def test_problems_and_render_agree_on_what_cannot_be_written(bad):
    assert registry.problems(reg(bad))
    with pytest.raises(registry.RegistryError):
        registry.render(reg(bad))


@pytest.mark.parametrize("bad", UNWRITABLE)
def test_whatever_render_writes_survives_a_default_text_mode_read(bad):
    try:
        text = registry.render(reg(bad))
    except registry.RegistryError:
        return
    assert registry.parse(read_back(text)) == reg(bad)


def test_an_auto_block_keeps_its_own_newlines_through_a_default_text_mode_read():
    original = reg(entry("alpha", auto="one\n\ntwo  \n  three"))
    assert registry.parse(read_back(registry.render(original))) == original


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("# Workspaces\n", "max_live"),
        ("# Workspaces\nmax_live: 8\nmax_live: 9\n", "max_live"),
        ("# Workspaces\nmax_live: many\n", "max_live"),
        ("# Workspaces\nmax_live: \u0663\n", "max_live"),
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


def test_a_healthy_registry_has_no_problems():
    parent = entry("alpha", frozen_head=SHA_B)
    child = entry("beta", parent="alpha", forked_at=SHA_B)
    assert registry.problems(reg(parent, child)) == []


@pytest.mark.parametrize(
    ("registry_under_test", "fragment"),
    [
        (reg(entry("a"), entry("a")), "The name 'a' is registered more than once."),
        (reg(entry("Bad Name")), "must be lowercase letters, digits and hyphens"),
        (reg(entry("root")), "The name 'root' is reserved."),
        (reg(entry("replay")), "The name 'replay' is reserved."),
        (reg(entry("-leading")), "must be lowercase letters, digits and hyphens"),
        (reg(entry("abcdef012345")), "reserved for the replay workspaces of commits"),
        (reg(entry("a", parent="nope")), "The parent 'nope' of 'a' is not registered."),
        (reg(entry("a", parent="a")), "'a' is its own parent."),
        (
            reg(entry("a", parent="b", frozen_head=SHA), entry("b", parent="a", frozen_head=SHA)),
            "The parent chain of 'a' loops.",
        ),
        (reg(entry("a", branch="ws/other")), "The branch of 'a' is 'ws/other', it must be 'ws/a'."),
        (reg(entry("a", path="elsewhere/a")), "The path of 'a' is 'elsewhere/a', it must be"),
        (reg(entry("a", status="merged")), "'a' is closed but closed_at or result is empty."),
        (reg(entry("a", status="done", closed_at=T1, result=SHA)), "The status of 'a' is 'done', it must be one of"),
        (reg(entry("a", result=SHA)), "'a' is active but has closed_at or result set."),
        (reg(entry("a", created="yesterday")), "The created of 'a' is 'yesterday', it must be an ISO time."),
        (reg(entry("a", forked_at="abc")), "The forked_at of 'a' is 'abc', it must be a full sha."),
        (reg(entry("a", why="")), "The why of 'a' is empty."),
        (reg(entry("a", frozen_head=SHA)), "The frozen_head of 'a' is set but it has no live children."),
        (reg(entry("a"), entry("b", parent="a")), "The frozen_head of 'a' is empty but it has live children."),
        (
            reg(entry("a", frozen_head="abc"), entry("b", parent="a")),
            "The frozen_head of 'a' is 'abc', it must be empty or a full sha.",
        ),
        (
            reg(entry("a", status="merged", closed_at=T1, result="abc")),
            "The result of 'a' is 'abc', it must be empty or a full sha.",
        ),
        (
            reg(entry("a", status="merged", closed_at=T1, result=SHA), entry("b", parent="a")),
            "'b' is active under a closed parent 'a'.",
        ),
        (reg(entry("a"), max_live=0), "max_live is 0, it must be at least 1."),
        (reg(entry("a", why=" x")), "The why of 'a' is ' x', it must be one line without padding."),
        (reg(entry("a", notes=("x\ny",))), "A note of 'a' is 'x\\ny', it must be one non-empty line without padding."),
        (reg(entry("a", auto="## h")), "The auto block of 'a' would be read back as something else."),
        (reg(entry("a", auto="x\ry")), "The auto block of 'a' has a line break other than a newline."),
    ],
)
def test_problems_names_each_broken_invariant(registry_under_test, fragment):
    found = registry.problems(registry_under_test)
    assert any(fragment in problem for problem in found), found


def test_a_cycle_is_reported_for_every_entry_that_reaches_it():
    cycle = reg(
        entry("a", parent="b", frozen_head=SHA),
        entry("b", parent="a", frozen_head=SHA),
        entry("c", parent="a"),
    )
    found = registry.problems(cycle)
    for name in ("a", "b", "c"):
        assert f"The parent chain of '{name}' loops." in found, found


def test_name_problem_accepts_lowercase_words_joined_by_hyphens():
    assert registry.name_problem("fast-admission-2") is None
    assert registry.name_problem("root") is not None
    assert registry.name_problem("") is not None


@pytest.mark.parametrize("name", ["abcdef012345", "012345678901"])
def test_a_name_of_twelve_hex_digits_is_reserved_for_replay_workspaces_and_says_the_pattern(name):
    problem = registry.name_problem(name)
    assert problem is not None and "[0-9a-f]{12}" in problem and "replay workspaces of commits" in problem, problem


@pytest.mark.parametrize("name", ["abcdef01234", "abcdef0123456", "abcdef012345-x", "abcdef01234g", "x-abcdef012345"])
def test_a_name_that_only_resembles_twelve_hex_digits_is_accepted(name):
    assert registry.name_problem(name) is None


def test_root_is_never_frozen_whatever_hangs_under_it():
    only = reg(entry("alpha"))
    assert registry.children(only, "root") == [entry("alpha")]
    assert not registry.is_frozen(only, "root")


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
    [
        entry("alpha"),
        entry("new", parent="nope"),
        entry("Bad Name"),
        entry("new", why="a\nb"),
        entry("new", why=" padded"),
        entry("new", notes=("a\rb",)),
        entry("new", auto="## heading"),
    ],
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


@pytest.mark.parametrize(("text", "when"), [("two\nlines", T1), ("carriage\rreturn", T1), ("", T1)])
def test_noted_refuses_a_note_that_render_could_not_write(text, when):
    with pytest.raises(registry.RegistryError, match="line without padding"):
        registry.noted(reg(entry("alpha")), "alpha", text, when)


@pytest.mark.parametrize("when", ["garbage", "late\nnight", "", "2026-13-45"])
def test_noted_refuses_a_time_that_is_not_iso(when):
    with pytest.raises(registry.RegistryError, match="ISO time"):
        registry.noted(reg(entry("alpha")), "alpha", "text", when)


def test_touched_refuses_a_time_that_is_not_iso():
    with pytest.raises(registry.RegistryError, match="ISO time"):
        registry.touched(reg(entry("alpha")), "alpha", "garbage")


def test_closing_a_child_of_root_closes_that_entry_and_changes_nothing_else():
    base = reg(entry("alpha"), entry("beta"))
    after = registry.closed(base, "alpha", "merged", T1, SHA_B)
    assert registry.get(after, "alpha") == replace(entry("alpha"), status="merged", closed_at=T1, result=SHA_B)
    assert registry.get(after, "beta") == entry("beta")
    assert after.max_live == base.max_live and len(after.entries) == 2


def test_closing_the_only_live_child_unfreezes_its_parent():
    base = reg(entry("alpha", frozen_head=SHA_B), entry("beta", parent="alpha", forked_at=SHA_B))
    for status in ("merged", "discarded"):
        after = registry.closed(base, "beta", status, T1, SHA)
        assert registry.get(after, "alpha") == entry("alpha"), status
        assert registry.get(after, "beta").status == status
        assert not registry.is_frozen(after, "alpha")


def test_a_closed_sibling_does_not_keep_the_parent_frozen():
    done = entry("beta", parent="alpha", status="discarded", closed_at=T1, result=SHA)
    base = reg(entry("alpha", frozen_head=SHA), done, entry("gamma", parent="alpha"))
    after = registry.closed(base, "gamma", "merged", T1, SHA_B)
    assert registry.get(after, "alpha").frozen_head == ""


def test_a_parent_with_another_live_child_is_frozen_at_the_head_it_now_has():
    base = reg(entry("alpha", frozen_head=SHA), entry("beta", parent="alpha"), entry("gamma", parent="alpha"))
    after = registry.closed(base, "beta", "merged", T1, SHA_B, parent_head=SHA_B)
    assert registry.get(after, "alpha").frozen_head == SHA_B
    assert [e.name for e in registry.children(after, "alpha")] == ["gamma"]


def test_without_a_parent_head_a_parent_with_another_live_child_keeps_its_freeze():
    base = reg(entry("alpha", frozen_head=SHA), entry("beta", parent="alpha"), entry("gamma", parent="alpha"))
    after = registry.closed(base, "beta", "discarded", T1, SHA_B)
    assert registry.get(after, "alpha").frozen_head == SHA


def test_the_parent_head_does_not_freeze_a_parent_that_has_no_other_live_child():
    base = reg(entry("alpha", frozen_head=SHA), entry("beta", parent="alpha"))
    after = registry.closed(base, "beta", "merged", T1, SHA_B, parent_head=SHA_B)
    assert registry.get(after, "alpha").frozen_head == ""


def test_a_registry_with_a_closed_entry_renders_and_parses_back_equal():
    base = reg(entry("alpha", frozen_head=SHA), entry("beta", parent="alpha"), entry("gamma", parent="alpha"))
    after = registry.closed(base, "beta", "merged", T1, SHA_B, parent_head=SHA_B)
    assert registry.problems(after) == []
    assert registry.parse(registry.render(after)) == after


def test_closed_entries_stay_in_the_registry_in_their_original_order():
    base = reg(entry("alpha"), entry("beta"), entry("gamma"))
    after = registry.closed(registry.closed(base, "beta", "merged", T1, SHA_B), "alpha", "discarded", T1, SHA)
    assert [e.name for e in after.entries] == ["alpha", "beta", "gamma"]
    assert [e.status for e in after.entries] == ["discarded", "merged", "active"]


@pytest.mark.parametrize("status", ["active", "done", "", "Merged", "merged "])
def test_closed_refuses_a_status_that_is_not_merged_or_discarded(status):
    with pytest.raises(registry.RegistryError, match="'merged' or 'discarded'"):
        registry.closed(reg(entry("alpha")), "alpha", status, T1, SHA)


@pytest.mark.parametrize("when", ["garbage", "", "2026-13-45", "late\nnight"])
def test_closed_refuses_a_time_that_is_not_iso(when):
    with pytest.raises(registry.RegistryError, match="ISO time"):
        registry.closed(reg(entry("alpha")), "alpha", "merged", when, SHA)


@pytest.mark.parametrize("result", ["abc", "", "a" * 39, "A" * 40, f" {SHA}", f"{SHA}\n"])
def test_closed_refuses_a_result_that_is_not_a_full_sha(result):
    with pytest.raises(registry.RegistryError, match="result"):
        registry.closed(reg(entry("alpha")), "alpha", "merged", T1, result)


def test_closed_refuses_an_unknown_name():
    with pytest.raises(registry.RegistryError, match="ghost"):
        registry.closed(reg(entry("alpha")), "ghost", "merged", T1, SHA)


@pytest.mark.parametrize("status", ["merged", "discarded"])
def test_closed_refuses_an_entry_that_is_already_closed(status):
    base = reg(entry("alpha", status="merged", closed_at=T0, result=SHA))
    with pytest.raises(registry.RegistryError, match="already merged"):
        registry.closed(base, "alpha", status, T1, SHA_B)


def test_closed_refuses_an_entry_that_still_has_a_live_child():
    base = reg(entry("alpha", frozen_head=SHA_B), entry("beta", parent="alpha", forked_at=SHA_B))
    with pytest.raises(registry.RegistryError, match="active under a closed parent 'alpha'"):
        registry.closed(base, "alpha", "merged", T1, SHA)


def test_refreshed_replaces_the_auto_block_of_one_entry_and_nothing_else():
    base = reg(entry("alpha", auto="old"), entry("beta", auto="keep"))
    after = registry.refreshed(base, "alpha", "2 commits\nsrl/a.py")
    assert registry.get(after, "alpha") == entry("alpha", auto="2 commits\nsrl/a.py")
    assert registry.get(after, "beta") == entry("beta", auto="keep")
    assert registry.problems(after) == [] and registry.parse(registry.render(after)) == after


@pytest.mark.parametrize("text", ["", "x  ", "one\n\n  two", "a <!-- auto -->", "#\n# h"])
def test_refreshed_accepts_what_render_can_write(text):
    after = registry.refreshed(reg(entry("alpha", auto="old")), "alpha", text)
    assert registry.get(after, "alpha").auto == text
    assert registry.parse(registry.render(after)) == after


@pytest.mark.parametrize(
    "text",
    [
        "a\rb",
        "a\r\nb",
        "a\x0bb",
        "a\u2028b",
        "\nx",
        "x\n",
        "\n",
        "## x",
        "a\n## x",
        "<!-- auto -->",
        "a\n<!-- auto -->",
    ],
)
def test_refreshed_refuses_text_that_render_could_not_read_back(text):
    with pytest.raises(registry.RegistryError, match="auto block"):
        registry.refreshed(reg(entry("alpha")), "alpha", text)


def test_refreshed_refuses_an_unknown_name():
    with pytest.raises(registry.RegistryError, match="ghost"):
        registry.refreshed(reg(entry("alpha")), "ghost", "text")


def test_entries_are_immutable_values():
    only = entry("alpha")
    with pytest.raises(AttributeError):
        only.name = "other"  # type: ignore[misc]
    assert replace(only, why="x").why == "x" and only.why != "x"
