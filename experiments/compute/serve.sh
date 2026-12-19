#!/usr/bin/env bash
# Research only. Requires the compute patch on top of the corrected early-io tree.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cpu="${BUILD_DIR:?Set BUILD_DIR}/bin/libggml-cpu.so.1"
gpu="$here/../../tensor/libs4agent-prefill.so"
for key in S70_FUSE S70_VECTOR S70_DENSE S70_WIDE_TILES; do grep -aqF "$key" "$cpu"; done
for key in s70_dense_start s70_dense_join s70_finish_route; do grep -aqF "$key" "$gpu"; done
export READ_TIMING=normal READ_CHECK=0
export S70_FUSE=0 S70_DENSE=0 S70_VECTOR=0 S70_Q8_DOWN=1 S70_WIDE_TILES=0
unset S70_CHECK
case "${COMPUTE_MODE:-control}" in
    control) ;;
    dense) export S70_DENSE=1 S70_VECTOR=1 S70_WIDE_TILES=1 ;;
    fused|verify)
        export S70_FUSE=1 S70_DENSE=1 S70_VECTOR=1 S70_WIDE_TILES=1
        if [[ "$COMPUTE_MODE" == verify ]]; then
            export S70_CHECK=1 READ_CHECK=1
        fi ;;
    *) echo 'Choose control, dense, fused or verify' >&2; exit 2 ;;
esac
exec bash "$here/../early-io/serve.sh"
