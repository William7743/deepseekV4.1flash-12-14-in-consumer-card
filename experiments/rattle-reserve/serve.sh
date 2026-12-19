#!/usr/bin/env bash
# Disposable one-slot CPU-cache test, with the same Rattle gate across arms.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cpu="${BUILD_DIR:?Set BUILD_DIR to a private build}/bin/libggml-cpu.so.1"
for key in S75_RESERVE S75_WARM; do grep -aqF "$key" "$cpu"; done
export RATTLE_PROFILE=gate S75_RESERVE=0 S75_WARM=0
case "${RESERVE_PROFILE:-old}" in
    old) ;;
    large) export S75_RESERVE=1 ;;
    warm) export S75_RESERVE=1 S75_WARM=1 ;;
    *) echo 'Choose old, large or warm' >&2; exit 2 ;;
esac
case "${S75_AUDIT:-0}" in
    0|1) export S75_AUDIT="${S75_AUDIT:-0}" ;;
    *) exit 2 ;;
esac
exec bash "$here/../rattle-policy/serve.sh"
