#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
src="${1:?Pass the patched llama.cpp directory}"
build="${2:?Pass the build directory}"
lib="${3:?Pass the graph-enabled libs4tensor.so}"
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export LD_LIBRARY_PATH="$build/bin:$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
unset S4_MM_CPU_ORDER S4_DECODE_GRAPH
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT
# Copy the driver outside tensor/ so the patched include wins the quoted header search.
sed 's/for (int nt = 2;/for (int nt = 1;/' "$root/tensor/check-many.c" >"$scratch/check.c"
gcc -march=native -O3 -I"$src/ggml/include" -I"$src/ggml/src/ggml-cpu" "$scratch/check.c" \
    -L"$build/bin" -lggml-cpu -lggml-base -lm -o "$scratch/many"
"$scratch/many"
g++ -std=c++17 -O3 -march=native "$root/tensor/check-ab.cpp" -ldl -L"$build/bin" -lggml-cpu -o "$scratch/ab"
"$scratch/ab" "$lib"
S4_DECODE_GRAPH=1 "$scratch/ab" "$lib"
