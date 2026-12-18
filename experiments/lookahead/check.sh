#!/usr/bin/env bash
# Called from the device build in a private, temporary source tree.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
cd "${1:?Directory containing q8.mu and candidate.so}"
out="${2:?Select a new absolute directory for the results}"
[[ "$out" = /* && ! -e "$out" && ! -L "$out" ]]
mkdir -p "$out"
lib="${BUILD_DIR:?Set BUILD_DIR to the paired CPU build}/bin"
[[ "$lib" = /* && -r "$lib/libggml-cpu.so.1" ]]
export LD_LIBRARY_PATH="$lib:$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
cc=(-march=native -O3 -Wall -Wextra -I"$PWD" -L"$lib" -l:libggml-cpu.so.1)
gcc -std=gnu11 "$here/check-draft.c" "${cc[@]}" -o draft
./draft > "$out/draft.csv"
g++ -std=c++17 "$here/check-chain.cpp" "${cc[@]}" -ldl -o chain
mcc -O3 -Od3 -std=c++17 -x musa -mtgpu --cuda-gpu-arch=mp_22 \
    -I"$MUSA_HOME/include" -I"$PWD" "$here/check-ordered.mu" \
    -L"$MUSA_HOME/lib" -lmusart -lpthread -o ordered
./ordered > "$out/ordered.txt"
grep -Fx 'mismatches 0' "$out/ordered.txt"
export S4_DECODE_GRAPH=1
unset S4_MM_CPU_ORDER
for mask in 0 14 78 238 238 78 14 0; do
    echo "E27_Q8_MASK=$mask"
    E27_Q8_MASK=$mask ./chain "$PWD/candidate.so"
done > "$out/chain.txt"
