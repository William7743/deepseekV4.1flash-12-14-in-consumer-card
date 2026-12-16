#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
opts=(-O3 -Od3 -std=c++17 -x musa -mtgpu --cuda-gpu-arch=mp_22 -I"$MUSA_HOME/include" -fPIC)
obj="$(mktemp -d)"
trap 'rm -f "$obj/experts.o" "$obj/rows.o" "$obj/head.o"; rmdir "$obj"' EXIT
mcc "${opts[@]}" -c q8.mu -o "$obj/head.o"
mcc "${opts[@]}" -c experts.mu -o "$obj/experts.o"
mcc "${opts[@]}" -c rows.mu -o "$obj/rows.o"
g++ -shared -Wl,-z,defs -o libs4head.so "$obj/head.o" -L"$MUSA_HOME/lib" -lmusart -pthread
g++ -shared -Wl,-z,defs -o libs4tensor.so "$obj/experts.o" "$obj/rows.o" -L"$MUSA_HOME/lib" -lmusart -pthread
