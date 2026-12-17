#!/usr/bin/env bash
# Independent comparison with the pinned CPU library, without model files.
set -euo pipefail
umask 077
ulimit -c 0
here="$(cd "$(dirname "$0")" && pwd)"
src="$(cd "${1:?Path to pinned llama.cpp}" && pwd)/ggml"
bin="$(cd "${2:?Path to reference build}/bin" && pwd)"
out="${3:?Choose a new absolute directory for results}"
[[ "$out" = /* ]] || exit 2
mkdir "$out"
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$bin:$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=false
unset GGML_CPU_TILED_MM_FORCE
cd "$here"
opts=(-O3 -fopenmp -march=native -std=c++17 -I"$src/include" -I"$src/src/ggml-cpu")
libs=(-L"$bin" -lggml-cpu -lggml-base -pthread)
g++ "${opts[@]}" -mamx-tile -mamx-int8 check-cpu.cpp check-amx.cpp "${libs[@]}" -o "$out/amx"
g++ "${opts[@]}" check-host8.cpp "${libs[@]}" -o "$out/host8"
mcc -O3 -Od3 -std=c++17 -x musa -mtgpu --cuda-gpu-arch=mp_22 -I"$MUSA_HOME/include" \
    -I../../../tensor -fPIC -c check-gpu.mu -o "$out/check-gpu.o"
g++ "${opts[@]}" check-cpu.cpp "$out/check-gpu.o" "${libs[@]}" \
    -L"$MUSA_HOME/lib" -lmusart -Wl,-rpath-link,"$MUSA_HOME/lib" -o "$out/gpu"
for path in amx host8 gpu; do
    taskset -c "${CPU_LIST:-32-63}" "$out/$path" >"$out/$path.csv"
    echo "Checked $path"
done
