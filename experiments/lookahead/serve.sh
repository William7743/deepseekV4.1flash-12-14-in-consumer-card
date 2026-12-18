#!/usr/bin/env bash
# Run only from a dedicated build. Same weights, one slot and prompt budget.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
: "${BUILD_DIR:?Choose the paired CPU build}"
cpu="$BUILD_DIR/bin/libggml-cpu.so.1"
device="$here/../../tensor/libs4agent-prefill.so"
for flag in s4_prompt_shape24 E25_DRAFT E25_BONUS; do grep -aqF "$flag" "$cpu"; done
for flag in E24_ASYNC E25_DEVICE_TILES E27_Q8_MASK; do grep -aqF "$flag" "$device"; done
grep -aqF s4_prompt_shape24 "$BUILD_DIR/bin/libllama-server-impl.so"
for variable in "${!E24_@}" "${!E25_@}" "${!E26_@}" "${!E27_@}"; do
    if [[ -n "$variable" ]]; then unset "$variable"; fi
done
unset OMP_PROC_BIND OMP_PLACES S4_SPLIT_PLAN
export AGENT_UBATCH=512 AGENT_HISTORY=off AGENT_PANELS=host AGENT_VERIFY=off
export CACHE_MIB=2048 CPU_LIST=32-63
export E24_HISTORY=96 E24_ASYNC=1 E24_AUDIT=0 E25_DEVICE_TILES=1
export E25_DRAFT=1 E25_BONUS=3 E25_MAP_TTL=120 E25_COUNTS=1
export E26_ELASTIC=0 E27_Q8_MASK=14
case "${LOOKAHEAD_MODE:-measured}" in
    measured) ;;
    verify-draft) export E25_DRAFT_VERIFY=1 ;;
    *) echo "Use measured or verify-draft." >&2; exit 2 ;;
esac
exec bash "$here/../agent/prefill/serve.sh"
