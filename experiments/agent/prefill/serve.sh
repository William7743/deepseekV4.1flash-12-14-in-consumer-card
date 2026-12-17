#!/usr/bin/env bash
# Reuse the first-use launch contract and keep both libraries separate.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
base="$here/../../first-use/serve.sh"
: "${BUILD_DIR:?Build a separate CPU runtime from the patched tree}"
cpu="$BUILD_DIR/bin/libggml-cpu.so.1"
device="$here/../../../tensor/libs4agent-prefill.so"
for key in S4_AMX_VERIFY S4_HOST8_VERIFY S4_GROUP_TILED; do grep -aqF "$key" "$cpu"; done
for key in S4_GROUP_VERIFY S4_GROUP_COPY; do grep -aqF "$key" "$device"; done
unset S4_W8 S4_W8_Q S4_W8_A S4_W8_B S4_W8_MIN S4_W8_TRACE S4_W8_ORIGINAL_COPY
case "${AGENT_PANELS:-off}" in
    off) ;;
    host|split)
        grep -aqF 'S4_W8_MIN' "$cpu"
        grep -aqF 's4_wide8' "$device"
        if [[ "$AGENT_PANELS" = split ]]; then
            export S4_W8=1 S4_W8_Q=60 S4_W8_A=60 S4_W8_B=60 S4_W8_MIN=128
        fi ;;
    *) echo 'Use AGENT_PANELS=off, host or split' >&2; exit 2 ;;
esac
export FIRST_USE_VARIANT=balanced S4_PREFILL_POLICY=guarded
export S4_AMX=1 S4_GROUP_TILED=1 S4_GROUP_COPY=1 S4_HOST8=1
unset S4_AMX_VERIFY S4_GROUP_VERIFY S4_HOST8_VERIFY S4_HOST8_TRACE S4_AMX_TRACE S4_AGENT_TRACE
unset S4_SPLIT_SHADOW GGML_CPU_TILED_MM_FORCE
case "${AGENT_VERIFY:-off}" in
    off) ;;
    group) unset S4_AMX S4_HOST8; export S4_GROUP_VERIFY=1 ;;
    amx) unset S4_HOST8; export S4_GROUP_VERIFY=1 S4_AMX_VERIFY=1 ;;
    host8) export S4_HOST8_VERIFY=1 ;;
    all) export S4_GROUP_VERIFY=1 S4_AMX_VERIFY=1 S4_HOST8_VERIFY=1 ;;
    *) echo 'Use AGENT_VERIFY=off, group, amx, host8 or all' >&2; exit 2 ;;
esac
case "${AGENT_UBATCH:-512}" in
    512|1024|2048) ;;
    *) echo 'Use AGENT_UBATCH=512, 1024 or 2048' >&2; exit 2 ;;
esac
launch="$(sed -e 's|/libs4firstuse.so|/libs4agent-prefill.so|g' \
    -e "s/--batch-size 16384 --ubatch-size 512 /--batch-size 16384 --ubatch-size ${AGENT_UBATCH:-512} /" "$base")"
[[ "$launch" = *'libs4agent-prefill.so'* && "$launch" != *'libs4firstuse.so'* ]]
[[ "$launch" = *"--batch-size 16384 --ubatch-size ${AGENT_UBATCH:-512} --ctx-checkpoints 4"* ]]
# Optional prompt-only proposals on a separately patched DSpark build.
unset S4_HISTORY_MATCH S4_HISTORY_TRACE S4_HISTORY_BACKOFF S4_HISTORY_LONG_CAP
case "${AGENT_HISTORY:-off}" in
    off) ;;
    base4|copy4|copy5|base16|copy16)
        grep -aqF S4_HISTORY_MATCH "$BUILD_DIR/bin/libllama-common.so.1"
        export S4_HISTORY_TRACE=1 S4_HISTORY_BACKOFF=1
        case "$AGENT_HISTORY" in
            base4) cap=4 ;;
            copy4) cap=4; export S4_HISTORY_MATCH=3 ;;
            copy5) cap=5; export S4_HISTORY_MATCH=4 ;;
            base16) cap=16 ;;
            copy16) cap=16; export S4_HISTORY_MATCH=4 ;;
        esac
        [[ "$launch" == *'--spec-draft-n-max 4 '* ]]
        launch="${launch//--spec-draft-n-max 4 /--spec-draft-n-max $cap }"
        [[ "$launch" == *"--spec-draft-n-max $cap "* ]] ;;
    *) echo 'Choose a supported AGENT_HISTORY setting' >&2; exit 2 ;;
esac
exec bash -c "$launch" "$base"
