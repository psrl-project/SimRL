"""Run calibration or prediction for a compiled inference workload."""

import sys

from srl.cost.rollout.compiled_cli import main

if __name__ == "__main__":
    if sys.argv[1:2] != ["compiled"]:
        raise SystemExit("Use compiled workload --help for available actions.")
    main(sys.argv[2:])
