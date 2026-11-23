"""Evaluate the reporting gates on simulator results.

This module only judges results that were produced by a real simulation. It never derives a
performance number of its own, apart from the ratios the report needs.

Run as a script, `combine` gates a comparison whose sides ran in separate processes, usually in separate workspaces:

    python workflow/validate/scripts/gates.py combine <rows.json> <rows.json> --control <arm>
        --workspace <arm>=<workspace> ... --out <summary.json>

It imports no `srl`, so it runs directly, not through `workspace run`.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]

PASS, FAIL = "pass", "fail"


@dataclass(frozen=True)
class Gate:
    """One named pass/fail check on one result or on a set of rows."""

    name: str
    ok: bool
    detail: str


def _get(result: Mapping[str, Any], key: str, default: Any = None) -> Any:
    return result.get(key, default)


def gate_completed(result: Mapping[str, Any], n_versions: int) -> Gate:
    """Check the run consumed every version and never livelocked."""
    done = _get(result, "versions_done")
    live = bool(_get(result, "livelocked", False))
    ok = done == n_versions and not live
    return Gate("run_completed", ok, f"versions_done={done} expected={n_versions} livelocked={live}")


def gate_consumed_groups(result: Mapping[str, Any], expected: int) -> Gate:
    """Check the scheduler consumed the full group budget."""
    groups = _get(result, "consumed_groups")
    ok = groups == expected
    return Gate("consumed_groups", ok, f"consumed_groups={groups} expected={expected}")


def gate_tokens_per_group(
    result: Mapping[str, Any],
    control: Mapping[str, Any],
    tolerance: float = 0.01,
) -> Gate:
    """Check the arm trained on the same length mix as the control at the same point."""
    arm_tpg = _get(result, "tokens_per_group")
    base_tpg = _get(control, "tokens_per_group")
    if not arm_tpg or not base_tpg:
        return Gate("tokens_per_group", False, "missing tokens_per_group")
    ratio = arm_tpg / base_tpg
    ok = abs(ratio - 1.0) <= tolerance
    return Gate("tokens_per_group", ok, f"ratio={ratio:.4f} tolerance={tolerance}")


def gate_differs(result: Mapping[str, Any], control: Mapping[str, Any], keys: Sequence[str]) -> Gate:
    """Check the treatment is not byte-identical to the control on any reported field."""
    same = [key for key in keys if _get(result, key) == _get(control, key)]
    ok = len(same) < len(keys)
    return Gate("treatment_differs", ok, f"identical_on={same or 'none'}")


def _spread(rows: Sequence[Mapping[str, Any]], value_of: Callable[[Mapping[str, Any]], Any]) -> dict[Any, list[str]]:
    """Group the row ids of `rows` by `value_of(row)`, an empty value counting as None."""
    by_value: dict[Any, list[str]] = {}
    for row in rows:
        by_value.setdefault(value_of(row) or None, []).append(str(_get(row, "row_id", "?")))
    return by_value


def gate_same_driver(rows: Sequence[Mapping[str, Any]]) -> Gate:
    """Check every row was built by the same driver file, by the sha256 of its bytes."""
    if not rows:
        return Gate("same_driver", False, "no rows")
    by_driver = _spread(rows, lambda row: (_get(row, "rerun") or {}).get("script_sha256"))
    if None in by_driver:
        return Gate("same_driver", False, f"no driver hash on {sorted(by_driver[None])}")
    if len(by_driver) == 1:
        (only,) = by_driver
        return Gate("same_driver", True, f"driver {only[:12]} on {len(rows)} rows")
    spread = {key[:12]: sorted(ids) for key, ids in by_driver.items()}
    return Gate("same_driver", False, f"{len(by_driver)} different drivers: {spread}")


def _fingerprint(row: Mapping[str, Any]) -> str | None:
    """Return the row's code fingerprint, or None when absent."""
    return (_get(row, "code") or {}).get("fingerprint")


def _root(row: Mapping[str, Any]) -> str | None:
    """Return the row's recorded code root, or None when absent."""
    return (_get(row, "code") or {}).get("root")


def _absolute(path: Any) -> bool:
    """Return whether path is a non-empty absolute path, so resolving it never depends on the current directory."""
    return isinstance(path, (str, Path)) and bool(str(path)) and Path(path).is_absolute()


def _resolved(path: str | Path) -> str:
    """Return the real absolute form of an absolute path."""
    return str(Path(path).resolve())


def gate_same_code(rows: Sequence[Mapping[str, Any]], arm_roots: Mapping[str, str | Path] | None = None) -> Gate:
    """
    Check the rows of one comparison ran on one code per workspace, by fingerprint.

    Args:
        rows (Sequence[Mapping[str, Any]]): Every row of the comparison.
        arm_roots (Mapping[str, str | Path] | None): The directory each arm was declared to run in, or None when
            every arm ran in one workspace. Rows are grouped by their arm's declared directory, never by arm, so an
            edit between two arms of one workspace still fails. Each row's `code.root` must be the directory its arm
            declared. Declared directories and recorded roots must be absolute.

    Returns:
        Gate: `same_code`, passing when every group holds exactly one fingerprint.
    """
    if not rows:
        return Gate("same_code", False, "no rows")
    by_code = _spread(rows, _fingerprint)
    if None in by_code:
        return Gate("same_code", False, f"no code identity on {sorted(by_code[None])}")
    if arm_roots is None:
        if len(by_code) == 1:
            (only,) = by_code
            return Gate("same_code", True, f"code {only[:12]} on {len(rows)} rows")
        spread = {key[:12]: sorted(ids) for key, ids in by_code.items()}
        return Gate("same_code", False, f"{len(by_code)} different fingerprints: {spread}")
    relative_arms = sorted(arm for arm, path in arm_roots.items() if not _absolute(path))
    if relative_arms:
        return Gate("same_code", False, f"the directory declared for {relative_arms} is not absolute")
    declared = {arm: _resolved(path) for arm, path in arm_roots.items()}
    undeclared = sorted(str(_get(row, "row_id", "?")) for row in rows if _get(row, "arm") not in declared)
    if undeclared:
        return Gate("same_code", False, f"no workspace declared for the arm of {undeclared}")
    rootless = sorted(str(_get(row, "row_id", "?")) for row in rows if not _root(row))
    if rootless:
        return Gate("same_code", False, f"no code.root recorded on {rootless}")
    relative_rows = sorted(str(_get(row, "row_id", "?")) for row in rows if not _absolute(_root(row)))
    if relative_rows:
        return Gate("same_code", False, f"code.root is not absolute on {relative_rows}")
    outside = sorted(
        str(_get(row, "row_id", "?")) for row in rows if _resolved(_root(row)) != declared[_get(row, "arm")]
    )
    if outside:
        return Gate("same_code", False, f"ran outside its declared workspace: {outside}")
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(declared[_get(row, "arm")], []).append(row)
    per_workspace = {where: _spread(members, _fingerprint) for where, members in groups.items()}
    split = {
        where: {key[:12]: sorted(ids) for key, ids in found.items()}
        for where, found in per_workspace.items()
        if len(found) > 1
    }
    if split:
        return Gate("same_code", False, f"more than one fingerprint in a workspace: {split}")
    shown = {where: next(iter(found))[:12] for where, found in per_workspace.items()}
    return Gate("same_code", True, f"one fingerprint per workspace on {len(rows)} rows: {shown}")


SOFT_KEYS = ("span", "consumed_tokens", "mean_concurrency", "peak_concurrency")
"""Fields where a treatment matching the control signals an unwired flag rather than a result."""


def evaluate_point(
    result: Mapping[str, Any],
    control: Mapping[str, Any],
    *,
    n_versions: int,
    batch_size: int,
    tolerance: float = 0.01,
    soft_keys: Sequence[str] = SOFT_KEYS,
) -> list[Gate]:
    """
    Run every per-point gate.

    Args:
        result (Mapping[str, Any]): Treatment arm result for this point.
        control (Mapping[str, Any]): Control arm result for the same point.
        n_versions (int): Training versions the run was asked for.
        batch_size (int): Prompt groups per version.
        tolerance (float): Relative band for the consumption-set gate.
        soft_keys (Sequence[str]): Fields checked by `gate_differs`.

    Returns:
        list[Gate]: One entry per gate, in a fixed order.
    """
    return [
        gate_completed(result, n_versions),
        gate_consumed_groups(result, batch_size * n_versions),
        gate_tokens_per_group(result, control, tolerance),
        gate_differs(result, control, soft_keys),
    ]


def geometric_mean(values: Sequence[float]) -> float:
    """Return the geometric mean of positive `values`.

    Raises:
        ValueError: When `values` is empty or holds a non-positive entry.
    """
    if not values or any(value <= 0 for value in values):
        raise ValueError(f"geometric_mean needs positive values, got {values!r}.")
    return math.exp(statistics.mean(math.log(value) for value in values))


def speedup(control: Mapping[str, Any], result: Mapping[str, Any]) -> float:
    """Return the control's span over the treatment's span."""
    return float(_get(control, "span")) / float(_get(result, "span"))


def summarize(points: Sequence[Mapping[str, Any]]) -> dict:
    """
    Aggregate gated point comparisons.

    Args:
        points (Sequence[Mapping[str, Any]]): Rows with `name`, `speedup`, and `gates`, where a
            gate row is `{"name": str, "ok": bool}`.

    Returns:
        dict: Gated geometric mean, the per-point speedups that contributed, and the failures.
    """
    gated = [row for row in points if all(gate["ok"] for gate in row["gates"])]
    failed = [row for row in points if row not in gated]
    return {
        "n_points": len(points),
        "n_gated": len(gated),
        "geomean_speedup": geometric_mean([row["speedup"] for row in gated]) if gated else float("nan"),
        "per_point": {row["name"]: row["speedup"] for row in gated},
        "failed": {row["name"]: [g["name"] for g in row["gates"] if not g["ok"]] for row in failed},
    }


def _as_dict(gate: Gate) -> dict[str, Any]:
    return {"name": gate.name, "ok": gate.ok, "detail": gate.detail}


MEASURED_KEYS = (
    "span", "versions_done", "consumed_groups", "tokens_per_group", "consumed_tokens", "mean_concurrency",
    "peak_concurrency",
)
"""Fields `collect.measure` records that the gates and the report read from every row."""


def _check_rows(rows: Sequence[Any]) -> None:
    """Raise `ValueError` naming the rows that are malformed, miss a measured field, or share a `row_id`."""
    malformed = [
        index
        for index, row in enumerate(rows)
        if not isinstance(row, Mapping) or not all(isinstance(row.get(key), str) for key in ("point", "arm", "row_id"))
    ]
    if malformed:
        raise ValueError(f"Rows at positions {malformed} are not a mapping with a string point, arm and row_id.")
    for row in rows:
        absent = [key for key in MEASURED_KEYS if key not in row]
        if absent:
            raise ValueError(f"The row {row['row_id']!r} has no {absent}.")
        span = row["span"]
        if isinstance(span, bool) or not isinstance(span, (int, float)) or not span > 0:
            raise ValueError(f"The row {row['row_id']!r} has span {span!r}, which is not a positive number.")
    seen: dict[str, int] = {}
    for index, row in enumerate(rows):
        key = row["row_id"]
        if key in seen:
            raise ValueError(f"The row_id {key!r} is on the rows at positions {seen[key]} and {index}.")
        seen[key] = index


def judge(
    rows: Sequence[Mapping[str, Any]],
    *,
    control: str,
    points: Mapping[str, Mapping[str, int]],
    arm_roots: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """
    Gate one comparison: the control's completion at every point, every other arm against it, G5 and the driver gate.

    Args:
        rows (Sequence[Mapping[str, Any]]): Rows from `rerunspec.attach`, from one process or merged from several.
        control (str): The arm every other arm is compared with.
        points (Mapping[str, Mapping[str, int]]): `{"n_versions", "batch_size"}` of every point the rows are at.
        arm_roots (Mapping[str, str | Path] | None): Passed to `gate_same_code`.

    Returns:
        dict: `rows` with `speedup` added, `control_failures`, `verdicts`, `summary`, `gates` and `ok`, which is true
            only when every control finished, every verdict passed, and both set-level gates passed.

    Raises:
        ValueError: When a row is not a mapping with string `point`, `arm` and `row_id`, lacks a measured field or has
            no positive `span`, when two rows share a `row_id`, when a row is at a point `points` does not describe,
            or when a point has no control row.
    """
    _check_rows(rows)
    unknown = sorted({row["point"] for row in rows} - set(points))
    if unknown:
        raise ValueError(f"Rows at {unknown} have no n_versions and batch_size in points.")
    controls = {row["point"]: row for row in rows if row["arm"] == control}
    missing = sorted({row["point"] for row in rows} - set(controls))
    if missing:
        raise ValueError(f"No {control!r} row at {missing}, so no speedup can be measured there.")
    rows = [{**row, "speedup": speedup(controls[row["point"]], row)} for row in rows]
    control_failures: dict[str, list[dict[str, Any]]] = {}
    for name, base in controls.items():
        want = points[name]
        checks = (
            gate_completed(base, want["n_versions"]),
            gate_consumed_groups(base, want["batch_size"] * want["n_versions"]),
        )
        broken = [_as_dict(gate) for gate in checks if not gate.ok]
        if broken:
            control_failures[name] = broken
    verdicts = []
    for row in rows:
        if row["arm"] == control:
            continue
        want = points[row["point"]]
        found = evaluate_point(
            row, controls[row["point"]], n_versions=want["n_versions"], batch_size=want["batch_size"]
        )
        verdicts.append(
            {"name": row["row_id"], "speedup": row["speedup"], "gates": [_as_dict(gate) for gate in found]}
        )
    same_code, same_driver = gate_same_code(rows, arm_roots), gate_same_driver(rows)
    summary = summarize(verdicts)
    ok = not control_failures and summary["n_gated"] == len(verdicts) and same_code.ok and same_driver.ok
    return {
        "rows": rows,
        "control_failures": control_failures,
        "verdicts": verdicts,
        "summary": summary,
        "gates": {"same_code": _as_dict(same_code), "same_driver": _as_dict(same_driver)},
        "ok": ok,
    }


def render(judgement: Mapping[str, Any]) -> str:
    """Return the lines an experiment prints for a `judge` result."""
    lines = []
    for name, broken in judgement["control_failures"].items():
        lines.extend(f"control at {name} [FAIL] {gate['name']}: {gate['detail']}" for gate in broken)
    if judgement["control_failures"]:
        lines.append("A control did not finish its workload, so no speedup against it can be reported.")
    by_id = {row["row_id"]: row for row in judgement["rows"]}
    for verdict in judgement["verdicts"]:
        row = by_id[verdict["name"]]
        lines.append(
            f"{verdict['name']}: span={row['span']:.0f} speedup={verdict['speedup']:.4f} "
            f"conc={row['mean_concurrency']:.1f} groups={row['consumed_groups']}"
        )
        lines.extend(f"  [{'PASS' if g['ok'] else 'FAIL'}] {g['name']}: {g['detail']}" for g in verdict["gates"])
    lines.extend(f"[{'PASS' if g['ok'] else 'FAIL'}] {g['name']}: {g['detail']}" for g in judgement["gates"].values())
    lines.append(json.dumps(judgement["summary"], indent=1))
    return "\n".join(lines)


def summary_document(judgement: Mapping[str, Any], workspaces: Mapping[str, Mapping[str, str]]) -> dict:
    """
    Return the content of a comparison's `summary.json`.

    Args:
        judgement (Mapping[str, Any]): What `judge` returned.
        workspaces (Mapping[str, Mapping[str, str]]): `{arm: {"name", "path"}}` for exactly the arms in the rows,
            from `sides_of` or from the declarations.

    Returns:
        dict: `rows`, `summary`, `gates`, `workspaces`, `ok` and `control_failures`. The analysis unit reads `rows`.
    """
    return {
        "rows": judgement["rows"],
        "summary": judgement["summary"],
        "gates": judgement["gates"],
        "workspaces": {arm: dict(side) for arm, side in workspaces.items()},
        "ok": judgement["ok"],
        "control_failures": judgement["control_failures"],
    }


def _workspace_modules():
    """Import the `workspace` package's `git`, `registry` and `store`, which this script uses only for paths."""
    shared = str(ROOT / "workflow" / "_shared" / "scripts")
    if shared not in sys.path:
        sys.path.insert(0, shared)
    from workspace import git, registry, store

    return git, registry, store


def workspace_path(name: str) -> Path:
    """
    Return the directory a side named `name` runs in.

    Args:
        name (str): `root` for the main checkout, or the name of a dev workspace.

    Returns:
        Path: The main checkout, or the dev workspace's directory under it. The workspace need not exist.

    Raises:
        ValueError: When `name` cannot name a dev workspace, or git cannot locate the main checkout.
    """
    git, registry, store = _workspace_modules()
    try:
        if name == registry.ROOT:
            return git.main_checkout(ROOT)
        problem = registry.name_problem(name)
        if problem is not None:
            raise ValueError(problem)
        return store.workspaces_dir(ROOT) / name
    except git.GitError as error:
        raise ValueError(f"The workspace {name!r} cannot be located: {error}") from error


def workspace_name(path: str | Path) -> str:
    """
    Return the name of the workspace whose directory is `path`, the inverse of `workspace_path`.

    Args:
        path (str | Path): A directory, compared by its real path.

    Returns:
        str: `root` for the main checkout, or the name of the dev workspace that is a direct child of the
            workspaces directory.

    Raises:
        ValueError: When `path` is neither, or git cannot locate the main checkout.
    """
    git, registry, store = _workspace_modules()
    try:
        main = git.main_checkout(ROOT).resolve()
        base = store.workspaces_dir(ROOT).resolve()
    except git.GitError as error:
        raise ValueError(f"The workspace of {path} cannot be located: {error}") from error
    resolved = Path(path).resolve()
    if resolved == main:
        return registry.ROOT
    if resolved.parent == base:
        problem = registry.name_problem(resolved.name)
        if problem is not None:
            raise ValueError(f"{path} is under {base} but is not a workspace: {problem}")
        return resolved.name
    raise ValueError(f"{path} is neither the main checkout {main} nor a workspace directly under {base}.")


def sides_of(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, str]]:
    """
    Return the workspace each arm of `rows` ran in, from the `code.root` its rows recorded.

    Args:
        rows (Sequence[Mapping[str, Any]]): Rows from `rerunspec.attach`.

    Returns:
        dict: `{arm: {"name", "path"}}` for exactly the arms in `rows`.

    Raises:
        ValueError: When a row has no absolute `code.root`, when an arm's rows ran in more than one directory, or
            when a directory is no workspace.
    """
    unrooted = sorted(str(_get(row, "row_id", "?")) for row in rows if not _absolute(_root(row)))
    if unrooted:
        raise ValueError(f"No absolute code.root is recorded on {unrooted}, so their workspace is unknown.")
    roots: dict[str, set[str]] = {}
    for row in rows:
        roots.setdefault(row["arm"], set()).add(_resolved(_root(row)))
    split = {arm: sorted(found) for arm, found in roots.items() if len(found) > 1}
    if split:
        raise ValueError(f"These arms ran in more than one directory: {split}.")
    return {arm: {"name": workspace_name(path), "path": path} for arm, (path,) in roots.items()}


def load_sides(paths: Sequence[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Read the rows files of a comparison's sides.

    Args:
        paths (Sequence[Path]): Files an experiment wrote with `--rows-out`, each `{"rows", "points"}`.

    Returns:
        tuple: Every row, and the points of all the files merged.

    Raises:
        ValueError: When a file cannot be read or is not a document holding a list `rows` and a dict `points`, when
            a `row_id` appears twice across the files, or when two files describe one point differently.
    """
    rows: list[dict[str, Any]] = []
    points: dict[str, Any] = {}
    point_owner: dict[str, Path] = {}
    row_owner: dict[str, Path] = {}
    for path in map(Path, paths):
        try:
            side = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise ValueError(f"{path} cannot be read as JSON: {error!r}.") from error
        shaped = isinstance(side, dict) and isinstance(side.get("rows"), list) and isinstance(side.get("points"), dict)
        if not shaped:
            raise ValueError(f"{path} is not a rows file holding a list `rows` and a dict `points`.")
        for name, want in side["points"].items():
            if name in points and points[name] != want:
                raise ValueError(
                    f"{path} describes the point {name!r} differently from {point_owner[name]}, "
                    "so they ran different drivers."
                )
            points[name] = want
            point_owner.setdefault(name, path)
        for row in side["rows"]:
            key = row.get("row_id") if isinstance(row, dict) else None
            if isinstance(key, str):
                if key in row_owner:
                    raise ValueError(f"The row_id {key!r} is in both {row_owner[key]} and {path}.")
                row_owner[key] = path
        rows.extend(side["rows"])
    return rows, points


def _declarations(items: Sequence[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for item in items:
        arm, sep, name = item.partition("=")
        if not sep or not arm or not name:
            raise ValueError(f"--workspace takes <arm>=<workspace>, not {item!r}.")
        if arm in found:
            raise ValueError(f"--workspace names the arm {arm!r} twice.")
        found[arm] = name
    return found


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run the `combine` command.

    Returns:
        int: 0 when every gate passed, 1 when any did not, a control failure included, 2 on an input error. A summary
            is written for 0 and 1. An existing `--out` is removed first, so a run that exits 2 leaves none behind.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    combine = commands.add_parser(
        "combine", help="Gate the rows of a comparison whose sides ran in separate processes."
    )
    combine.add_argument("rows", nargs="+", type=Path, help="A rows file each side wrote with --rows-out.")
    combine.add_argument("--control", required=True, help="The arm every other arm is compared with.")
    combine.add_argument(
        "--workspace", action="append", default=[], help="<arm>=<workspace>, once per arm, root allowed."
    )
    combine.add_argument("--out", type=Path, required=True, help="Where summary.json is written.")
    args = parser.parse_args(argv)
    if args.out.resolve() in {Path(path).resolve() for path in args.rows}:
        print(f"gates combine: --out {args.out} is one of the rows files and would overwrite it.", file=sys.stderr)
        return 2
    args.out.unlink(missing_ok=True)
    try:
        names = _declarations(args.workspace)
        declared = {arm: {"name": name, "path": str(workspace_path(name))} for arm, name in names.items()}
        rows, points = load_sides(args.rows)
        judgement = judge(
            rows, control=args.control, points=points,
            arm_roots={arm: side["path"] for arm, side in declared.items()} if declared else None,
        )
        ran = {row["arm"] for row in rows}
        unused = sorted(set(declared) - ran)
        if unused:
            raise ValueError(f"--workspace declares {unused}, which have no rows.")
        undeclared = sorted(ran - set(declared)) if declared else []
        if undeclared:
            raise ValueError(f"--workspace is given but does not declare {undeclared}, whose rows are in the files.")
        sides = declared or sides_of(judgement["rows"])
    except ValueError as error:
        print(f"gates combine: {error}", file=sys.stderr)
        return 2
    print(render(judgement))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary_document(judgement, sides), indent=1))
    return 0 if judgement["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
