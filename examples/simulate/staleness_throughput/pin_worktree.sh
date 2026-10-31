#!/usr/bin/env bash
# Print the path of a worktree pinned at HEAD, creating it if needed.
#
# Simulations run from here rather than the working tree, so that a commit
# landing while a sweep is in flight cannot change the code underneath it.
# The risk is not a crash: a sweep whose points come from two code versions
# still finishes and still prints throughputs, and `sweep.sh`'s own gate
# checks the engine `.so` md5 only, so a Python-side change passes it.
#
# `outputs/` is symlinked rather than copied: it is gitignored, so a fresh
# worktree has neither the workload traces nor the fitted cost artifacts a
# run needs, and run data belongs in one place regardless of which checkout
# produced it.
set -euo pipefail

MAIN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
HEAD_SHA="$(git -C "${MAIN_DIR}" rev-parse --short HEAD)"
WORKTREE="${PIN_BASE:-/tmp/simrl-pinned}-${HEAD_SHA}"

if [[ ! -d "${WORKTREE}/srl" ]]; then
    rm -rf "${WORKTREE}"
    git -C "${MAIN_DIR}" worktree add --detach "${WORKTREE}" HEAD >&2
fi
ln -sfn "${MAIN_DIR}/outputs" "${WORKTREE}/outputs"

# The engine is a tracked binary, so the worktree carries its own copy. A
# mismatch means the checkout is not the build the main tree is running.
main_so="$(md5sum "${MAIN_DIR}"/srl/_engine_cpp*.so | cut -d" " -f1)"
pinned_so="$(md5sum "${WORKTREE}"/srl/_engine_cpp*.so | cut -d" " -f1)"
if [[ "${main_so}" != "${pinned_so}" ]]; then
    echo "Engine .so differs between ${MAIN_DIR} and ${WORKTREE}." >&2
    exit 1
fi

echo "${WORKTREE}"
