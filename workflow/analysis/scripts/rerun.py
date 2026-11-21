"""Re-run one sweep row on the workspace's current code, and refuse to proceed if it differs.

The simulator is deterministic, so a re-run of the same spec reproduces the
row exactly. That makes the comparison a real gate rather than a formality: a
mismatch means the spec does not capture everything the original run depended
on, and any diagnosis built on it would describe a different run.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from srl.simulator.measure import GATED_KEYS

_SHARED = str(Path(__file__).resolve().parents[2] / "_shared" / "scripts")
if _SHARED not in sys.path:
    sys.path.insert(0, _SHARED)

from workspace import identity  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run(
    row: dict[str, Any],
    root: Path,
    trace_dir: Path,
    probes: Sequence[str] = (),
    allow_silent_probes: bool = False,
    plugin_dir: Path | None = None,
):
    """
    Re-run `row` with every telemetry stream written to `trace_dir`.

    Args:
        row (dict): A summary row carrying `rerun`.
        root (Path): Repository root the driver's `script` is relative to. A process that `workspace run` started
            looks it up in the workspace it runs in instead.
        trace_dir (Path): Where the re-run writes its streams. Use a local
            disk: the shared filesystem runs near its quota.
        probes (Sequence[str]): Registered probe names to attach, each writing `probe/<name>`.
            Attaching probes does not change what is measured, and `fidelity` against the original
            row is what shows it. A re-run with probes that is not bit-identical to its row is a
            probe that perturbed the run, and must not be used.
        allow_silent_probes (bool): Whether a probe that wrote nothing is acceptable. By default it
            is an error, because a probe that never fired proves nothing about itself.
        plugin_dir (Path | None): Where scratch plugins live. Probes are loaded from its `probes/`
            subdirectory. None means `workflow/analysis/experiments/` under the code root, a workspace.

    Returns:
        tuple: The finished simulator, its `SimResult`, and the instance count.

    Raises:
        RuntimeError: When the driver did not run at the `full` telemetry level, or a probe wrote no record.
        CodeMismatch: When the row carries no code identity, or the code of this workspace changed after the
            row was recorded.
    """
    identity.same_code(row.get("code"), f"Row {row.get('row_id', '?')}")
    script = identity.code_root(root) / row["rerun"]["script"]
    driver = _load(f"rerun_driver_{abs(hash(script))}", script)
    trace_dir.mkdir(parents=True, exist_ok=True)
    sim, n_instances = driver.build(row["rerun"]["spec"], trace_dir)
    if sim.telemetry.level != "full":
        raise RuntimeError(
            f"{script.name} did not run at the full telemetry level, which diagnose needs. "
            "Set telemetry_level='full' in the driver's build()."
        )
    bus = None
    if probes:
        import srl.diagnosis.probes  # noqa: F401  (registers the promoted probes)
        from srl._discovery import import_plugin_files
        from srl.telemetry.probe import attach_probes, build_probe

        scratch = plugin_dir or identity.code_root(identity.ROOT) / "workflow" / "analysis" / "experiments"
        import_plugin_files(scratch / "probes", "analysis_scratch.probes")

        bus = attach_probes(sim, [build_probe(name) for name in probes])
    result = sim.run()
    sim.telemetry.close()
    silent = [name for name, count in (bus.records if bus else {}).items() if count == 0]
    if silent and not allow_silent_probes:
        raise RuntimeError(f"Probes wrote no record, so they never observed anything: {silent}.")
    return sim, result, n_instances


def fidelity(row: dict[str, Any], measured: dict[str, Any]) -> list[tuple[str, bool, str]]:
    """
    Compare a re-run against the row it came from.

    Args:
        row (dict): The original summary row.
        measured (dict): `collect.measure` output for the re-run.

    Returns:
        list[tuple[str, bool, str]]: One `(key, ok, detail)` per gated field.
            Floats must agree to 1e-9 relative, counts exactly. Any False
            means stop: the diagnosis would describe a different run.
    """
    out = []
    for key in GATED_KEYS:
        if key not in row or key not in measured:
            out.append((key, False, f"missing from {'row' if key not in row else 'rerun'}"))
            continue
        want, got = row[key], measured[key]
        if isinstance(want, float) or isinstance(got, float):
            ok = abs(got - want) <= 1e-9 * max(1.0, abs(want))
        else:
            ok = got == want
        out.append((key, ok, f"row={want!r} rerun={got!r}"))
    return out
