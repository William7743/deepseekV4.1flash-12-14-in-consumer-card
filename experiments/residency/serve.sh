#!/usr/bin/env bash
# Isolated testing only. Keep the production server and its data separate.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
: "${LAB:?Use a new private absolute directory for the single-slot test}"
: "${BUILD_DIR:?Use a separate llama.cpp build with both lab patches applied}"
[[ "$LAB" = /* && -d "$LAB" && ! -e "$LAB/control" && ! -e "$LAB/choice" ]]
test -f "$root/tensor/libs4residency.so"
grep -aqF s4_progress_config "$BUILD_DIR/bin/libggml-cpu.so.1"
grep -aqF S4_WIDTH_PATH "$BUILD_DIR/bin/libllama-common.so.1"
grep -aqF s4_cont_prime "$root/tensor/libs4residency.so"
export LEAN_PACK=1 THREADS=14 S4_SPLIT_SLOTS=3450
export S4_DECODE=1 S4_DECODE_QUERY=1 S4_DECODE_ROWS=1 S4_DECODE_GRAPH=1
export S4_SPARSE=1 S4_AGENT_INDEX=1 S4_AGENT_TAIL=64 S4_X18_TRACE=1
export S4_CONTINUATION=127 S4_CONTINUATION_TRACE=1
export S4_CONTINUATION_CONTROL="$LAB/control" S4_WIDTH_PATH="$LAB/choice"
export PORT="${PORT:-18082}" SLOT_DIR="${SLOT_DIR:-$LAB/slots}"
mkdir -p "$SLOT_DIR"
( set -o noclobber
  printf '127 0 0\n' > "$S4_CONTINUATION_CONTROL"
  printf '2\n' > "$S4_WIDTH_PATH"
)
base="$root/tensor/serve.sh"
launch="$(sed -e 's|/libs4tensor.so|/libs4residency.so|g' \
    -e 's/--batch-size 512 --ubatch-size 512/--batch-size 16384 --ubatch-size 512 --ctx-checkpoints 4/' \
    -e 's/--host 127.0.0.1/--timeout 72000 --host 127.0.0.1/' \
    -e 's/S4_SPLIT_PERCENT=54 S4_WIDE=1/S4_SAFE_PREFILL=1 S4_SPLIT_PERCENT=54 S4_WIDE=1/' \
    -e 's/--spec-draft-n-max 2 /--spec-draft-n-max 5 /' "$base")"
[[ "$launch" == *"/libs4residency.so"* && "$launch" == *"--ctx-checkpoints 4"* ]]
[[ "$launch" == *"--timeout 72000 --host 127.0.0.1"* ]]
[[ "$launch" == *"--spec-draft-n-max 5 "* && "$launch" == *"S4_SAFE_PREFILL=1 S4_SPLIT_PERCENT=54"* ]]
exec bash -c "$launch" "$base" tensor-wide-engram
