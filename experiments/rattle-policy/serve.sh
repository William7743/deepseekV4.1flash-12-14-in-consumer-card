#!/usr/bin/env bash
# Single-slot experiment. All profiles use the same patched common library.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
lib="${BUILD_DIR:?Set BUILD_DIR to a private build}/bin/libllama-common.so.1"
grep -aqF 'S74_GATE' "$lib"
grep -aqF 'S74_TWO' "$lib"
export S74_GATE=0 S74_TWO=0 SPEC_PROFILE=cost
case "${RATTLE_PROFILE:-old}" in
    old) ;;
    gate) export S74_GATE=1 ;;
    two) export S74_GATE=1 S74_TWO=1 ;;
    verify) export S74_GATE=1 S74_TWO=1 SPEC_PROFILE=verify ;;
    *) echo 'Choose old, gate, two or verify' >&2; exit 2 ;;
esac
exec bash "$here/../spec-policy/serve.sh"
