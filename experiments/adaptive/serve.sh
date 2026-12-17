#!/usr/bin/env bash
# Source the settings for the measured process, independent of the client.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
: "${BUILD_DIR:?Use a dedicated adaptive build}"
: "${MODEL:?First 1214 Q2_K_S shard}"
: "${DRAFT:?Matching 1214 DSpark GGUF}"
test -r "$root/tensor/libs4adaptive.so" && test -r "$root/tensor/libs4head.so"
grep -aqF s4_set_workload "$root/tensor/libs4adaptive.so"
grep -aqF s4_end_workload "$root/tensor/libs4adaptive.so"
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
source "$here/settings.sh"
export S4_MIXED_WORKLOAD=1 S4_CONTINUATION=127
export S4_DECODE=1 S4_DECODE_QUERY=1 S4_DECODE_ROWS=1 S4_DECODE_GRAPH=1
export S4_SPARSE=1 S4_AGENT_INDEX=1 S4_AGENT_TAIL=64
export LEAN_PACK=1 THREADS=14 S4_SPLIT_SLOTS=3450 PORT="${PORT:-18082}"
case "${CACHE_MIB:-0}" in
    0|2048) ;;
    *) echo 'Use CACHE_MIB=0 or CACHE_MIB=2048' >&2; exit 2;;
esac
base="$root/tensor/serve.sh"
launch="$(sed -e 's|/libs4tensor.so|/libs4adaptive.so|g' \
    -e 's/--batch-size 512 --ubatch-size 512/--batch-size 16384 --ubatch-size 512 --ctx-checkpoints 4/' \
    -e 's/--host 127.0.0.1/--timeout 72000 --host 127.0.0.1/' \
    -e 's/S4_SPLIT_PERCENT=54 S4_WIDE=1/S4_SAFE_PREFILL=1 S4_SPLIT_PERCENT=54 S4_WIDE=1/' \
    -e "s/--cache-ram 2048 /--cache-ram ${CACHE_MIB:-0} /" \
    -e 's/--spec-draft-n-max 2 /--spec-draft-n-max 4 /' "$base")"
[[ "$launch" == *"/libs4adaptive.so"* && "$launch" == *"--ctx-checkpoints 4"* ]]
[[ "$launch" == *"--spec-draft-n-max 4 "* && "$launch" == *"S4_SAFE_PREFILL=1 S4_SPLIT_PERCENT=54"* ]]
[[ "$launch" == *"--cache-ram ${CACHE_MIB:-0} "* && "$launch" == *"--timeout 72000 --host 127.0.0.1"* ]]
exec bash -c "$launch" "$base" tensor-wide-engram
