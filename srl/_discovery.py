"""Import every module of a plugin package, or every file of a scratch directory, so adding a plugin is adding a file.

A registry that is filled by an explicit import list needs an edit to an existing file for every new
entry. `import_package_modules` fills the registries of the packages that hold promoted plugins
(`srl.diagnosis.readers`, `srl.diagnosis.probes`). `import_plugin_files` loads the scratch plugins an
analysis agent writes under `workflow/analysis/experiments/`, which are not part of any package.
"""

from __future__ import annotations

import importlib
import importlib.util
import pkgutil
import sys
from collections.abc import Iterable
from pathlib import Path


def import_package_modules(package: str, path: Iterable[str]) -> list[str]:
    """
    Import each module found under `path` as a submodule of `package`.

    Args:
        package (str): The dotted name of the package whose modules are imported.
        path (Iterable[str]): The package's `__path__`.

    Returns:
        list[str]: The submodule names imported, in the order `pkgutil` yields them.

    Raises:
        ImportError: When a module fails to import. The message names the module, since the
            underlying error alone does not say which plugin file is broken.
    """
    imported = []
    for module in pkgutil.iter_modules(list(path)):
        try:
            importlib.import_module(f"{package}.{module.name}")
        except Exception as error:
            raise ImportError(f"Plugin module {package}.{module.name} failed to import: {error}.") from error
        imported.append(module.name)
    return imported


def import_plugin_files(directory: Path | str, namespace: str) -> list[str]:
    """
    Import every `*.py` file in `directory`, so the plugins in it register themselves.

    A file is imported once per process. Calling this again returns nothing for files already
    loaded, which lets the replay and the diagnosis each call it without registering anything twice.
    Files whose name starts with an underscore are skipped. A file that fails to import does not
    stop the others in the same directory: every working file still registers, and the failures are
    all named together once every file has been tried.

    Args:
        directory (Path | str): The scratch directory. A missing directory is not an error.
        namespace (str): A dotted prefix for the module names, e.g. `analysis_scratch.readers`. It
            keeps two kinds of plugin from sharing a name in `sys.modules`.

    Returns:
        list[str]: The file stems imported by this call, in name order.

    Raises:
        ImportError: When one or more files failed to import. The message names every failed file
            and its error.
    """
    imported = []
    failures: list[tuple[Path, Exception]] = []
    for path in sorted(Path(directory).glob("*.py")):
        if path.name.startswith("_"):
            continue
        name = f"{namespace}.{path.stem}"
        if name in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as error:
            del sys.modules[name]
            failures.append((path, error))
            continue
        imported.append(path.stem)
    if failures:
        detail = "; ".join(f"{path} failed to import: {error}" for path, error in failures)
        raise ImportError(f"Plugin files failed to import: {detail}.")
    return imported
