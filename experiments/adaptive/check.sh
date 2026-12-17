#!/usr/bin/env bash
# Small checks for the three low-level components that can run without model files.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="${1:?Pass the patched llama.cpp source tree}"
: "${BUILD_DIR:?Use the adaptive build}"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
flags=(-O2 -std=c++17 -Wall -Wextra -pthread -I"$here")
for name in plan embed; do
    g++ "${flags[@]}" "$here/test-$name.cpp" -o "$work/$name"
    "$work/$name"
done
export LD_LIBRARY_PATH="$BUILD_DIR/bin:${MUSA_HOME:-/usr/local/musa}/lib:${LD_LIBRARY_PATH:-}"
g++ "${flags[@]}" -I"$src/ggml/include" "$here/test-zero.cpp" -L"$BUILD_DIR/bin" \
    -lggml-cpu -lggml-base -o "$work/zero"
env -u S4_LAZY_ZERO "$work/zero"
S4_LAZY_ZERO=1 "$work/zero"
