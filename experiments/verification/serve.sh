#!/usr/bin/env bash
# Single-slot benchmark only. Keep the previous cache and draft settings.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cpu="${BUILD_DIR:?Use the separate verification build}/bin/libggml-cpu.so.1"
device="$here/../../tensor/libs4agent-prefill.so"
for key in S76_CLOCK S76_VIEW S76_PANEL S76_TINY S76_SYNC; do grep -aqF "$key" "$cpu"; done
for key in s76_borrow s76_release; do grep -aqF "$key" "$device"; done
unset E52_CHECK S4_PAIR_ROWS_CHECK
export RESERVE_PROFILE=warm S75_AUDIT=0 S76_CLOCK=1
export S76_SYNC=0 S76_VIEW=0 S76_TINY=0 S76_PANEL=0 S76_PAIR=0 S76_CHECK=0
case "${VERIFY_PROFILE:-old}" in
    old) ;;
    host|pair|audit)
        export S76_SYNC=1 S76_VIEW=1 S76_TINY=1 S76_PANEL=1
        if [[ "$VERIFY_PROFILE" != host ]]; then export S76_PAIR=1; fi
        if [[ "$VERIFY_PROFILE" == audit ]]; then
            export S76_CHECK=1 S75_AUDIT=1 S4_PAIR_ROWS_CHECK=1
        fi
        ;;
    *) echo 'Choose old, host, pair or audit' >&2; exit 2 ;;
esac
exec bash "$here/../rattle-reserve/serve.sh"
