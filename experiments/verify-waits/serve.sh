#!/usr/bin/env bash
# One client, private benchmark replica. Keep the same routed host path.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cpu="${BUILD_DIR:?Use the separate wait experiment build}/bin/libggml-cpu.so.1"
device="$here/../../tensor/libs4agent-prefill.so"
for flag in S76_SYNC S76_CLOCK S75_RESERVE S77_POLL;do grep -aqF "$flag" "$cpu";done
for flag in s76_borrow s76_release S77_DMA;do grep -aqF "$flag" "$device";done
unset E52_CHECK S4_PAIR_ROWS_CHECK
export SPEC_PROFILE=cost S74_GATE=1 S74_TWO=0
export S75_RESERVE=1 S75_WARM=1 S75_AUDIT=0
export S76_SYNC=1 S76_VIEW=1 S76_TINY=1 S76_PANEL=1 S76_PAIR=0 S76_CHECK=0 S76_CLOCK=1
case "${VERIFY_TIMERS:-1}" in
    0) export S76_CLOCK=0 ;;
    1) ;;
    *) echo 'VERIFY_TIMERS must be 0 or 1' >&2; exit 2 ;;
esac
export S77_POLL=0 S77_DMA=0 S77_AUDIT=0
case "${WAITS_PROFILE:-old}" in
    old) ;;
    plain) export S74_GATE=0 ;;
    dma) export S74_GATE=0 S77_DMA=1 ;;
    pump) export S74_GATE=0 S77_DMA=1 S77_POLL=1 ;;
    audit) export S74_GATE=0 S77_DMA=1 S77_POLL=1 S77_AUDIT=1 ;;
    *) echo 'Choose old, plain, dma, pump or audit' >&2; exit 2 ;;
esac
exec bash "$here/../spec-policy/serve.sh"
