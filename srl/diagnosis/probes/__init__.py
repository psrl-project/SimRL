"""Diagnosis probes.

Importing this package registers every probe in `srl.telemetry.probe.PROBE_REGISTRY`. It imports every
module in the package, so adding a probe is adding a file and needs no edit here.
"""

from __future__ import annotations

from ..._discovery import import_package_modules

import_package_modules(__name__, __path__)
