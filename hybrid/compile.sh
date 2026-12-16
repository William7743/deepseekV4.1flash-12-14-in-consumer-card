#!/usr/bin/env bash
# Compile the optional extension only. No user paths are baked into the library.
set -euo pipefail
cd "$(dirname "$0")"
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
flags=(-Od3 -std=c++17 -x musa -mtgpu --cuda-gpu-arch=mp_22 -fPIC -I"$MUSA_HOME/include")
obj="$(mktemp -d)"
trap 'rm -f "$obj/experts.o" "$obj/rows.o"; rmdir "$obj"' EXIT
mcc "${flags[@]}" -c experts.mu -o "$obj/experts.o"
mcc "${flags[@]}" -c rows.mu -o "$obj/rows.o"
g++ -shared -Wl,-z,defs -o libs4hybrid.so "$obj/experts.o" "$obj/rows.o" -L"$MUSA_HOME/lib" -lmusart -pthread
