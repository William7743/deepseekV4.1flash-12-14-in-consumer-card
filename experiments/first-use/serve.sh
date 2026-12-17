#!/usr/bin/env bash
# Source the settings for the measured process, independent of the client.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
: "${BUILD_DIR:?Use a dedicated first-use build}"
: "${MODEL:?First 1214 Q2_K_S shard}"
: "${DRAFT:?Matching 1214 DSpark GGUF}"
test -r "$root/tensor/libs4firstuse.so" && test -r "$root/tensor/libs4head.so"
grep -aqF s4_set_workload "$root/tensor/libs4firstuse.so"
grep -aqF s4_end_workload "$root/tensor/libs4firstuse.so"
grep -aqF S4_MIXED_WORKLOAD "$BUILD_DIR/bin/libllama-common.so.1"
grep -aqF s4_dispatch_start "$BUILD_DIR/bin/libllama-server-impl.so"
grep -aqF s4_end_workload "$BUILD_DIR/bin/libllama-server-impl.so"
grep -aqF S4_KEEP_EMBED "$BUILD_DIR/bin/libggml-cpu.so.1"
grep -aqF S4_SKIP_GPU_ROWS "$BUILD_DIR/bin/libllama.so.1"
grep -aqF S4_LAZY_ZERO "$BUILD_DIR/bin/libggml-base.so.1"
unset S4_WIDTH_PATH S4_CONTINUATION_CONTROL S19_FAMILY S19_ROUTES S19_COUNTERS
unset S4_X18_TRACE S4_CONTINUATION_TRACE S19_REFRESH S4_ROUTE_LOG S4_SPLIT_PLAN
unset S19_MAP_THREADS S19_DRIFT S19_REPAIR_MB
unset S19_RETIRE S19_PRIME_WORKERS S19_INCOMING S19_HOST_MIB S19_COOL_WORKERS S19_PREFILL_DRIFT
unset S19_ANCHOR_MIB S19_RESTORE_LONG S19_FAST_REFIT S19_FINISH_MIB
# Do not inherit workload knobs or trace paths from a previous experiment.
for variable in "${!E20_@}" "${!S19_@}"; do
    if [[ -n "$variable" ]]; then unset "$variable"; fi
done
source "$here/settings.sh"
if [[ "${FIRST_USE_VARIANT:-balanced}" != overlap ]]; then
    grep -aqF s4_stage_prior20 "$root/tensor/libs4firstuse.so"
fi
grep -aqF s4_stage_matrix20 "$BUILD_DIR/bin/libggml-cpu.so.1"
grep -aqF s4_flush_session_io "$BUILD_DIR/bin/libggml-cpu.so.1"
grep -aqF E20_COLD_BOOT "$BUILD_DIR/bin/libllama.so.1"
export S4_MIXED_WORKLOAD=1 S4_CONTINUATION=127
variant="${FIRST_USE_VARIANT:-balanced}"
case "$variant" in
    base) ;;
    balanced) export E20_SHARED=54 ;;
    tier-gpu) export E20_TIERS=1 ;;
    tier-cpu) export E20_TIERS=1 S4_CONTINUATION=103 ;;
    tier-distinct) export E20_TIERS=1 E20_SHARED=0 S19_DUP=0 ;;
    tier-mix) export E20_TIERS=1 E20_SHARED=54 ;;
    tier-early) export E20_TIERS=1 E20_SHARED=0 E20_SWAP=1 ;;
    overlap|cycles)
        : "${PRIVATE_TRACE_DIR:?Choose a private, empty directory}"
        test -d "$PRIVATE_TRACE_DIR" && [[ "$PRIVATE_TRACE_DIR" = /* ]] || exit 2
        export CACHE_MIB=0
        if [[ "$variant" == overlap ]]; then
            grep -aqF E20_TIMELINE "$BUILD_DIR/bin/libggml-cpu.so.1"
            unset E20_REPEATS E20_COLD_BOOT E20_INSTALL E20_COVERAGE E20_BOOT E20_REFIT
            export S19_CODING=55 S19_REPAIR_MB=4096 S19_MAP_THREADS=4 S19_PRIME_WORKERS=6
            export S19_INCOMING=1 S19_COOL_WORKERS=4 S19_RESERVE_MIB=1536
            export E20_HOST_TARGET=6656 E20_GPU_PRIOR=80 E20_TIMELINE=1 E20_TOGGLE=1
            export E20_DIR="$PRIVATE_TRACE_DIR"
        else
            grep -aqF E20_PERF "$BUILD_DIR/bin/libggml-cpu.so.1"
            unset E20_REFIT
            export S19_REPAIR_MB=4096 S19_RETIRE=0 E20_DIRECT=1098
            export E20_HOST_TARGET=6570 E20_COLD_BOOT=2800 E20_PERF="$PRIVATE_TRACE_DIR"
        fi ;;

    *) echo "Unknown first-use variant" >&2; exit 2;;
esac
if [[ "$variant" == balanced || "$variant" == tier-* ]]; then
    grep -aqF e20_index_bytes "$root/tensor/libs4firstuse.so"
fi
if [[ "$variant" == balanced || "$variant" == tier-distinct || "$variant" == tier-mix || "$variant" == tier-early ]]; then
    grep -aqF E20_SHARED "$root/tensor/libs4firstuse.so"
fi
if [[ "$variant" == tier-early ]]; then
    grep -aqF E20_SWAP "$root/tensor/libs4firstuse.so"
fi
export S4_DECODE=1 S4_DECODE_QUERY=1 S4_DECODE_ROWS=1 S4_DECODE_GRAPH=1
export S4_SPARSE=1 S4_AGENT_INDEX=1 S4_AGENT_TAIL=64
if [[ "$variant" == tier-cpu ]]; then unset S4_AGENT_INDEX; fi
export LEAN_PACK=1 THREADS=14 S4_SPLIT_SLOTS="$S19_CAPACITY" PORT="${PORT:-18082}"
case "${CACHE_MIB:-2048}" in
    0|2048) ;;
    *) echo 'Use CACHE_MIB=0 or CACHE_MIB=2048' >&2; exit 2;;
esac
base="$root/tensor/serve.sh"
launch="$(sed -e 's|/libs4tensor.so|/libs4firstuse.so|g' \
    -e 's/--batch-size 512 --ubatch-size 512/--batch-size 16384 --ubatch-size 512 --ctx-checkpoints 4/' \
    -e 's/--host 127.0.0.1/--timeout 72000 --host 127.0.0.1/' \
    -e 's/S4_SPLIT_PERCENT=54 S4_WIDE=1/S4_SAFE_PREFILL=1 S4_SPLIT_PERCENT=54 S4_WIDE=1/' \
    -e "s/--cache-ram 2048 /--cache-ram ${CACHE_MIB:-2048} /" \
    -e 's/--spec-draft-n-max 2 /--spec-draft-n-max 4 /' "$base")"
[[ "$launch" == *"/libs4firstuse.so"* && "$launch" == *"--ctx-checkpoints 4"* ]]
[[ "$launch" == *"--spec-draft-n-max 4 "* && "$launch" == *"S4_SAFE_PREFILL=1 S4_SPLIT_PERCENT=54"* ]]
[[ "$launch" == *"--cache-ram ${CACHE_MIB:-2048} "* && "$launch" == *"--timeout 72000 --host 127.0.0.1"* ]]
exec bash -c "$launch" "$base" tensor-wide-engram
