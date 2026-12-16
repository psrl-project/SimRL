"""dossier: the register of established facts and residuals an analysis excavates before it asks."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "dossier_under_test", ROOT / "workflow" / "analysis" / "scripts" / "dossier.py"
)
dos = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = dos
_spec.loader.exec_module(dos)

GOOD = """## F1: admit_quota opens 1+max_staleness buffers at once

- Established by: source read
- Pointer: `brief.json:73-80`
- Rules out: whether the gate has a separate warmup knob

## F2: the fleet empties inside the training steps, not during the waits

- Established by: stream reader fleet_zero
- Pointer: `brief.json#windows[2].mean_kv`
- Rules out: that fleet-empty time is an independent second loss

## U1: why a waited-on batch decodes slower than one that was ready

- Bounded by: F1, F2
- Tried: per-window decode rate from the brief::`brief.json#windows[2].mean_kv`
- Why undecided: the brief's window means mix both batches, so neither rate is attributable
- Would need: probe
"""


@pytest.fixture
def good(tmp_path: Path) -> Path:
    (tmp_path / "brief.json").write_text("{}\n")
    path = tmp_path / "dossier.md"
    path.write_text(GOOD)
    return path


def test_parse_reads_facts_and_residuals(good: Path) -> None:
    facts, residuals = dos.parse(good)
    assert [f.id for f in facts] == ["F1", "F2"]
    assert [u.id for u in residuals] == ["U1"]
    assert facts[0].established_by == "source read"
    assert facts[0].pointer == "brief.json:73-80"
    assert facts[1].text.startswith("the fleet empties")
    assert residuals[0].bounded_by == ("F1", "F2")
    assert residuals[0].would_need == "probe"
    assert residuals[0].absent == ()
    assert len(residuals[0].tried) == 1


def test_pointer_file_strips_a_line_range() -> None:
    assert dos.pointer_file("srl/policy/psrl.py:73-80") == "srl/policy/psrl.py"
    assert dos.pointer_file("what::`a.json#windows[2]`") == "a.json"


def test_ids_returns_both_sets(good: Path) -> None:
    assert dos.ids(good) == (frozenset({"F1", "F2"}), frozenset({"U1"}))


def test_ids_of_a_missing_file_are_empty(tmp_path: Path) -> None:
    assert dos.ids(tmp_path / "nope.md") == (frozenset(), frozenset())


def test_residual_returns_the_row_it_declares(good: Path) -> None:
    row = dos.residual(good, "U1")
    assert row is not None and row.would_need == "probe"
    assert dos.residual(good, "U9") is None
    assert dos.residual(good.parent / "nope.md", "U1") is None


def test_check_passes_a_good_dossier(good: Path, tmp_path: Path) -> None:
    assert dos.check(good, root=tmp_path) == []


def test_check_rejects_an_unknown_established_by(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(GOOD.replace("- Established by: source read", "- Established by: a hunch"))
    (tmp_path / "brief.json").write_text("{}\n")
    assert any("Established by" in m and "F1" in m for m in dos.check(path, root=tmp_path))


def test_check_rejects_an_unknown_would_need(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(GOOD.replace("- Would need: probe", "- Would need: thinking"))
    (tmp_path / "brief.json").write_text("{}\n")
    assert any("Would need" in m and "U1" in m for m in dos.check(path, root=tmp_path))


def test_check_rejects_a_residual_with_neither_tried_nor_absent(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(
        GOOD.replace(
            "- Tried: per-window decode rate from the brief::`brief.json#windows[2].mean_kv`\n", ""
        )
    )
    (tmp_path / "brief.json").write_text("{}\n")
    assert any("Tried" in m and "Absent" in m and "U1" in m for m in dos.check(path, root=tmp_path))


def test_check_accepts_a_residual_with_only_absent(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(
        GOOD.replace(
            "- Tried: per-window decode rate from the brief::`brief.json#windows[2].mean_kv`",
            "- Absent: per-batch decode rate::`brief.json#windows`",
        )
    )
    (tmp_path / "brief.json").write_text("{}\n")
    assert dos.check(path, root=tmp_path) == []


def test_check_rejects_a_pointer_whose_file_is_missing(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(GOOD)
    messages = dos.check(path, root=tmp_path)
    assert any("F1" in m and "Pointer" in m and "brief.json" in m for m in messages)


def test_check_rejects_a_tried_pointer_whose_file_is_missing(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(
        GOOD.replace(
            "- Tried: per-window decode rate from the brief::`brief.json#windows[2].mean_kv`",
            "- Tried: per-window decode rate::`gone.json#windows`",
        )
    )
    (tmp_path / "brief.json").write_text("{}\n")
    messages = dos.check(path, root=tmp_path)
    assert any("U1" in m and "Tried" in m and "gone.json" in m for m in messages)
    assert not any("F1" in m for m in messages)


def test_check_rejects_a_repeated_fact_id(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(GOOD.replace("## F2:", "## F1:"))
    (tmp_path / "brief.json").write_text("{}\n")
    assert any("F1" in m and "order" in m for m in dos.check(path, root=tmp_path))


def test_check_rejects_a_missing_why_undecided(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(
        GOOD.replace(
            "- Why undecided: the brief's window means mix both batches, so neither rate is attributable\n",
            "",
        )
    )
    (tmp_path / "brief.json").write_text("{}\n")
    assert any("Why undecided" in m and "U1" in m for m in dos.check(path, root=tmp_path))


def test_check_rejects_an_empty_heading_statement(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(GOOD.replace("## F1: admit_quota opens 1+max_staleness buffers at once", "## F1:"))
    (tmp_path / "brief.json").write_text("{}\n")
    assert any("F1" in m and "no statement" in m for m in dos.check(path, root=tmp_path))


def test_check_rejects_a_malformed_heading(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(GOOD.replace("## F2: the fleet empties", "### F2 the fleet empties"))
    (tmp_path / "brief.json").write_text("{}\n")
    messages = dos.check(path, root=tmp_path)
    assert any("F2" in m and "line" in m for m in messages)


def test_check_rejects_an_indented_row_heading(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(GOOD.replace("## F2: the fleet empties", " ## F2: the fleet empties"))
    (tmp_path / "brief.json").write_text("{}\n")
    assert any("F2" in m and "line" in m for m in dos.check(path, root=tmp_path))


def test_check_rejects_a_malformed_heading_with_no_colon(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(GOOD.replace("## F2: the fleet empties", "## F2 the fleet empties"))
    (tmp_path / "brief.json").write_text("{}\n")
    assert any("F2" in m and "line" in m for m in dos.check(path, root=tmp_path))


def test_check_rejects_a_duplicated_singleton_field(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(
        GOOD.replace(
            "- Pointer: `brief.json#windows[2].mean_kv`",
            "- Pointer: `brief.json#windows[2].mean_kv`\n- Pointer: `brief.json#windows[3].mean_kv`",
        )
    )
    (tmp_path / "brief.json").write_text("{}\n")
    assert any("F2" in m and "Pointer" in m and "stated 2 times" in m for m in dos.check(path, root=tmp_path))


def test_check_rejects_a_residual_with_no_bounded_by(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(GOOD.replace("- Bounded by: F1, F2\n", ""))
    (tmp_path / "brief.json").write_text("{}\n")
    assert any("Bounded by" in m and "U1" in m for m in dos.check(path, root=tmp_path))


def test_check_rejects_a_bare_established_by_prefix(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(GOOD.replace("- Established by: source read", "- Established by: source readXYZ"))
    (tmp_path / "brief.json").write_text("{}\n")
    assert any("Established by" in m and "F1" in m for m in dos.check(path, root=tmp_path))


def test_check_rejects_a_residual_bounded_by_an_unknown_fact(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(GOOD.replace("- Bounded by: F1, F2", "- Bounded by: F1, F9"))
    (tmp_path / "brief.json").write_text("{}\n")
    assert any("F9" in m for m in dos.check(path, root=tmp_path))


def test_check_rejects_a_fact_with_no_rules_out(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(GOOD.replace("- Rules out: whether the gate has a separate warmup knob\n", ""))
    (tmp_path / "brief.json").write_text("{}\n")
    assert any("Rules out" in m and "F1" in m for m in dos.check(path, root=tmp_path))


def test_check_rejects_out_of_order_ids(tmp_path: Path) -> None:
    path = tmp_path / "dossier.md"
    path.write_text(GOOD.replace("## F2:", "## F7:").replace("Bounded by: F1, F2", "Bounded by: F1, F7"))
    (tmp_path / "brief.json").write_text("{}\n")
    assert any("F7" in m for m in dos.check(path, root=tmp_path))
