#!/usr/bin/env bash
# Reuse the tensor launcher with only the verified AgentX changes.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
build="${BUILD_DIR:-$root/build-tensor}"
lib="$root/tensor/libs4continuation.so"
test -r "$lib"
grep -aqF S4_CONTINUATION "$build/bin/libllama.so.1"
grep -aqF S4_CONTINUATION_CONTROL "$build/bin/libggml-cpu.so.1"
export LEAN_PACK=1 THREADS=14 S4_SPLIT_SLOTS=3450
export S4_DECODE=1 S4_DECODE_QUERY=1 S4_DECODE_ROWS=1 S4_DECODE_GRAPH=1
export S4_SPARSE=1 S4_AGENT_INDEX=1 S4_AGENT_TAIL=64
export S4_CONTINUATION="${S4_CONTINUATION:-127}"
export PORT="${PORT:-18082}"
if ! [[ "$S4_CONTINUATION" =~ ^[0-9]{1,3}$ ]] || ((10#$S4_CONTINUATION > 255)); then
    echo "Invalid continuation mode" >&2
    exit 2
fi
if [[ -n "${S4_CONTINUATION_CONTROL:-}" && ! -r "$S4_CONTINUATION_CONTROL" ]]; then
    echo "Cannot read the requested test control file" >&2
    exit 2
fi
base="$root/tensor/serve.sh"
launch="$(sed -e 's|/libs4tensor.so|/libs4continuation.so|g' \
    -e 's/--batch-size 512 --ubatch-size 512/--batch-size 16384 --ubatch-size 512 --ctx-checkpoints 4/' \
    -e 's/--host 127.0.0.1/--timeout 72000 --host 127.0.0.1/' "$base")"
[[ "$launch" == *"/libs4continuation.so"* && "$launch" == *"--ctx-checkpoints 4"* ]]
[[ "$launch" == *"--timeout 72000 --host 127.0.0.1"* ]]
# In guarded mode, prefill groups with at least eight positions keep the
# original CPU tile order. Preserve the full 54% decode policy and seeding.
case "${S4_PREFILL_POLICY:-guarded}" in
    guarded)
        launch="${launch//S4_SPLIT_PERCENT=54 S4_WIDE=1/S4_SAFE_PREFILL=1 S4_SPLIT_PERCENT=54 S4_WIDE=1}"
        [[ "$launch" == *"S4_SAFE_PREFILL=1 S4_SPLIT_PERCENT=54 S4_WIDE=1"* ]]
        ;;
    wide) ;;
    *) echo "Use S4_PREFILL_POLICY=guarded or wide" >&2; exit 2 ;;
esac
# The parent directory of $0 is used by the original launcher.
exec bash -c "$launch" "$base" tensor-wide-engram
