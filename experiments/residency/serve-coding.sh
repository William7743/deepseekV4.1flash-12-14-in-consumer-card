#!/usr/bin/env bash
# Optional fixed-four coding experiment on the guarded baseline CPU build.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
: "${BUILD_DIR:?Use the continuation build without any lab patches}"
if grep -aqF S4_WIDTH_PATH "$BUILD_DIR/bin/libllama-common.so.1"; then
    echo "Use the unmodified draft library" >&2
    exit 2
fi
test -r "$root/tensor/libs4coding.so"
grep -aqF S4_CONTINUATION "$BUILD_DIR/bin/libllama.so.1"
grep -aqF S4_CONTINUATION_CONTROL "$BUILD_DIR/bin/libggml-cpu.so.1"
unset S4_WIDTH_PATH S4_CONTINUATION_CONTROL S4_X18_TRACE S4_CONTINUATION_TRACE
export S4_CONTINUATION=127
export S4_DECODE=1 S4_DECODE_QUERY=1 S4_DECODE_ROWS=1 S4_DECODE_GRAPH=1
export S4_SPARSE=1 S4_AGENT_INDEX=1 S4_AGENT_TAIL=64
export LEAN_PACK=1 THREADS=14 S4_SPLIT_SLOTS=3450 PORT="${PORT:-18082}"
base="$root/tensor/serve.sh"
launch="$(sed -e 's|/libs4tensor.so|/libs4coding.so|g' \
    -e 's/--batch-size 512 --ubatch-size 512/--batch-size 16384 --ubatch-size 512 --ctx-checkpoints 4/' \
    -e 's/--host 127.0.0.1/--timeout 72000 --host 127.0.0.1/' \
    -e 's/S4_SPLIT_PERCENT=54 S4_WIDE=1/S4_SAFE_PREFILL=1 S4_SPLIT_PERCENT=67 S4_WIDE=1/' \
    -e 's/--spec-draft-n-max 2 /--spec-draft-n-max 4 /' "$base")"
[[ "$launch" == *"/libs4coding.so"* && "$launch" == *"--ctx-checkpoints 4"* ]]
[[ "$launch" == *"--spec-draft-n-max 4 "* && "$launch" == *"S4_SAFE_PREFILL=1 S4_SPLIT_PERCENT=67"* ]]
[[ "$launch" == *"--timeout 72000 --host 127.0.0.1"* ]]
exec bash -c "$launch" "$base" tensor-wide-engram
