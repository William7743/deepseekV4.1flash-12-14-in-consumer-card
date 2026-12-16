#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root/tensor"
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
build="${BUILD_DIR:-$root/build-tensor}"
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$build/bin:$MUSA_HOME/lib:$PWD:${LD_LIBRARY_PATH:-}"
unset S4_MM_CPU_ORDER
tmp="$(mktemp -d)"
trap 'rm -f "$tmp/eg" "$tmp/many" "$tmp/q2" "$tmp/ab" "$tmp/head" "$tmp/compare"; rmdir "$tmp"' EXIT
src="${SOURCE_DIR:-$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$build/CMakeCache.txt")}"
gcc -march=native -O3 -I"$src/ggml/include" check-many.c -L"$build/bin" -lggml-cpu -lggml-base -lm -o "$tmp/many"
"$tmp/many"
g++ -std=c++17 -O3 -march=native ../bridge/test.cpp -L. -ls4head -L"$MUSA_HOME/lib" -lmusart -o "$tmp/head"
"$tmp/head"
g++ -std=c++17 -O3 -march=native check-eg.cpp -ldl -o "$tmp/eg"
"$tmp/eg" "$PWD/libs4head.so"
mcc -O3 -Od3 -std=c++17 -x musa -mtgpu --cuda-gpu-arch=mp_22 -I"$MUSA_HOME/include" \
 -L"$MUSA_HOME/lib" -L"$build/bin" check-q2.mu -lmusart -lggml-cpu -o "$tmp/q2"
"$tmp/q2"
g++ -std=c++17 -O3 -march=native check-ab.cpp -ldl -L"$build/bin" -lggml-cpu -o "$tmp/ab"
"$tmp/ab" "$PWD/libs4tensor.so"
if [[ -f "$root/bridge/libs4bridge.so" ]]; then
    g++ -std=c++17 -O3 -march=native compare-old.cpp -ldl -o "$tmp/compare"
    "$tmp/compare" "$root/bridge/libs4bridge.so" "$PWD/libs4head.so"
fi
