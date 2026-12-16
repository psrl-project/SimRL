"""Diagnosis figures beyond the four built in.

Importing this package imports every module in it, so a figure is added by adding a file that
decorates a function with `register_figure`. No existing file is edited.
"""

from __future__ import annotations

from ..._discovery import import_package_modules

import_package_modules(__name__, __path__)
