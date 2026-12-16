#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="${1:?Pass the patched llama.cpp directory}"
build="${2:?Pass the test build directory containing the extra hooks}"
lib="${3:?Pass the new projection and index library}"
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export LD_LIBRARY_PATH="$build/bin:$(dirname "$lib"):$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
export OMP_PLACES=cores OMP_PROC_BIND=close S4_SPARSE=1
unset S4_DECODE S4_AGENT_INDEX
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT
for task in attention index; do
    extra=()
    if [[ "$task" == index ]]; then extra=("$lib"); fi
    g++ -std=c++17 -O3 -march=native -fopenmp -I"$src/ggml/include" \
        "$here/check-$task.cpp" -L"$build/bin" -lggml-cpu "${extra[@]}" \
        -Wl,-rpath-link,"$build/bin" -Wl,-rpath-link,"$MUSA_HOME/lib" -o "$scratch/$task"
    taskset -c "${CHECK_CORES:-34-47}" "$scratch/$task" |tee "$scratch/$task.csv"
    awk -F, 'NR > 1 && ($(NF-1) != 0 || $NF != 0) {exit 1} END {if (NR<2) exit 1}' "$scratch/$task.csv"
done
