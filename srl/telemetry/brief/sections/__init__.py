"""Brief sections. Importing this package registers every section in `BRIEF_SECTION_REGISTRY`."""

from __future__ import annotations

from ...._discovery import import_package_modules

import_package_modules(__name__, __path__)
