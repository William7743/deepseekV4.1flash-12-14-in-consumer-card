#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
build="${BUILD_DIR:-$PWD/../build}"
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$build/bin:$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
tmp="$(mktemp -d)"
trap 'rm -f "$tmp/check"; rmdir "$tmp"' EXIT
mcc -Od3 -x musa -mtgpu --cuda-gpu-arch=mp_22 -std=c++17 -I"$MUSA_HOME/include" \
    -L"$MUSA_HOME/lib" -L"$build/bin" check.mu -lmusart -lggml-cpu -o "$tmp/check"
"$tmp/check"
