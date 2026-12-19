#!/usr/bin/env bash
# Opt-in single-client DSpark policy. Run one private process at a time.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
lib="${BUILD_DIR:?Set the candidate build directory}/bin/libllama-common.so.1"
grep -aqF S73_MODE "$lib"
grep -aqF S73_PICK "$lib"
export S73_TRACE=1 S73_CHECK=0 S73_PICK=0 S73_MODE=0
export COMPUTE_MODE=fused
case "${SPEC_PROFILE:-old}" in
    old) ;;
    rank) export S73_PICK=1 ;;
    cost) export S73_PICK=1 S73_MODE=1 ;;
    max) export S73_PICK=1 S73_MODE=2 ;;
    verify) export S73_PICK=1 S73_MODE=1 S73_CHECK=1 ;;
    *) echo 'Choose old, rank, cost, max or verify' >&2; exit 2 ;;
esac
exec bash "$here/../compute/serve.sh"
