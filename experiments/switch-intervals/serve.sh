#!/usr/bin/env bash
# Measured one-slot profile. Use a separate source and device build.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
: "${BUILD_DIR:?Select the matching host build}"
dev="$root/tensor/libs4agent-prefill.so"
cpu="$BUILD_DIR/bin/libggml-cpu.so.1"
for key in E31_SHARED E33_SPLIT E25_DRAFT s4_prompt_shape24; do grep -aqF "$key" "$cpu"; done
for key in E32_PAIR E25_DEVICE_TILES E27_Q8_MASK; do grep -aqF "$key" "$dev"; done
grep -aqF s4_prompt_shape24 "$BUILD_DIR/bin/libllama-server-impl.so"
for name in "${!E24_@}" "${!E25_@}" "${!E26_@}" "${!E27_@}" "${!E28_@}" "${!E29_@}" \
            "${!E30_@}" "${!E31_@}" "${!E32_@}" "${!E33_@}"; do
    [[ -z "$name" ]] || unset "$name"
done
unset OMP_PLACES OMP_PROC_BIND OMP_WAIT_POLICY S4_HISTORY_MATCH S4_HISTORY_TRACE
unset S4_HISTORY_BACKOFF S4_HISTORY_LONG_CAP S4_GROUP_VERIFY S4_AMX_VERIFY
unset S4_HOST8_VERIFY S4_HOST8_TRACE S4_W8 S4_W8_TRACE GGML_CPU_TILED_MM_FORCE
export FIRST_USE_VARIANT=balanced S4_PREFILL_POLICY=guarded
export S4_AMX=1 S4_HOST8=1 S4_GROUP_TILED=1 S4_GROUP_COPY=1
export S4_SWITCH_TRACE=1 CACHE_MIB=2048 GOMP_SPINCOUNT=2200
export E24_HISTORY=96 E24_ASYNC=1 E24_AUDIT=0 E25_DEVICE_TILES=1
export E25_DRAFT=1 E25_BONUS=3 E25_MAP_TTL=120 E25_COUNTS=1
export E26_ELASTIC=0 E27_Q8_MASK=14 E31_SHARED=1 E33_SPLIT=1
export E32_PAIR=0 E32_MIX=1 E32_MIN=2
if [[ "${S70_CHECK:-0}" = 1 && "${S70_DENSE:-0}" = 1 ]]; then
    export E31_CHECK=1
fi
case "${INTERVAL_MODE:-measured}" in
    measured) ;;
    paired) export E32_PAIR=1 ;;
    check) export E32_PAIR=1 E31_CHECK=1 E32_VERIFY=1 ;;
    *) echo "Use measured, paired or check" >&2; exit 2 ;;
esac
# Reuse the original fixed batch, endpoint, threads and model checks. Guard
# each replacement so changes in the underlying launcher fail visibly.
base="$here/../first-use/serve.sh"
launch="$(sed -e 's|/libs4firstuse.so|/libs4agent-prefill.so|g' \
    -e '/^source .*settings\.sh/a export E20_COLD_BOOT=3030' \
    -e 's/THREADS=14 /THREADS=18 /' "$base")"
[[ "$launch" == *'libs4agent-prefill.so'* && "$launch" != *'libs4firstuse.so'* ]]
[[ "$launch" == *'THREADS=18 '* && "$launch" == *'export E20_COLD_BOOT=3030'* ]]
[[ "$launch" == *'exec bash -c "$launch"'* ]]
tail='[[ "$launch" == *"S4_ROWS_Q=60 "* ]] || exit 2
launch="${launch//S4_ROWS_Q=60 /S4_ROWS_Q=35 }"
if [[ "${S4_FLOW_WIDE:-0}" = 1 ]]; then
    [[ "${E38_POLICY:-0}" =~ ^[23]$ && "$launch" == *"--spec-draft-n-max 4 "* ]] || exit 2
    launch="${launch//--spec-draft-n-max 4 /--spec-draft-n-max 5 }"
fi
exec bash -c "$launch" "$base" tensor-wide-engram'
launch="${launch%exec bash -c *}$tail"
exec bash -c "$launch" "$base"
