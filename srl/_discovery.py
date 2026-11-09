"""Import every module of a plugin package, so adding a plugin is adding a file.

A registry that is filled by an explicit import list needs an edit to an existing file for every new
entry. The packages that use this helper (`srl.diagnosis.readers`, `srl.diagnosis.probes`) are the
ones an analysis agent extends, and that agent may add files but may not change existing ones.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Iterable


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
