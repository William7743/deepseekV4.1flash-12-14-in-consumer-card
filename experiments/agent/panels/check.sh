#!/usr/bin/env bash
# Compare grouped AMX against single-tile AMX and dense rows against llamafile.
set -euo pipefail
umask 077
ulimit -c 0
here="$(cd "$(dirname "$0")" && pwd)"
src="$(cd "${1:?Path to patched llama.cpp}" && pwd)/ggml"
bin="$(cd "${2:?Reference build}/bin" && pwd)"
out="${3:?New absolute path for test output}"
[[ "$out" = /* ]] || exit 2
mkdir "$out"
device="$(cd "$here/../../../tensor" && pwd)"
patch="$src/src/ggml-cpu"
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export LD_LIBRARY_PATH="$device:$bin:$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=false
cd "$here"
opts=(-O3 -fopenmp -march=native -std=c++17 -I"$src/include" -I"$patch")
libs=(-L"$bin" -lggml-cpu -lggml-base -pthread)
grep -q 's4am_grouped' "$patch/s4-amx.h"
grep -aq 's4_wide8' "$device/libs4agent-prefill.so"
for n in 4 2 1; do
    g++ "${opts[@]}" -mamx-tile -mamx-int8 -DS4AM_GROUP="$n" check-amx.cpp "${libs[@]}" -o "$out/sweep$n"
    taskset -c "${CPU_LIST:-32-63}" "$out/sweep$n" >"$out/sweep$n.csv"
    echo "Checked AMX group $n"
done
for name in dense transfer; do
    g++ "${opts[@]}" "check-$name.cpp" "${libs[@]}" -L"$device" -ls4agent-prefill \
        -L"$MUSA_HOME/lib" -lmusart -Wl,-rpath-link,"$MUSA_HOME/lib" -o "$out/$name"
done
export S4_W8_ORIGINAL_COPY=1
taskset -c "${CPU_LIST:-32-63}" "$out/dense" >"$out/wide8.csv"
unset S4_W8_ORIGINAL_COPY
taskset -c "${CPU_LIST:-32-63}" "$out/transfer" >"$out/transfer.csv"
echo 'Checked both return paths'
