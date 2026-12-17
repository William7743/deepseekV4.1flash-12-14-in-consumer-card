#!/usr/bin/env bash
# Run only on an idle mp_22 device. The score oracle forces a complete upload.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
src="${1:?Path to lab-patched llama.cpp}"
build="${2:?Path to the matching CMake build}"
out="${3:?Use a new results directory}"
export S4_HYBRID_LIB="${4:-$root/tensor/libs4residency.so}"
test -r "$S4_HYBRID_LIB" && test ! -e "$out"
export LD_LIBRARY_PATH="$build/bin:${MUSA_HOME:-/usr/local/musa}/lib:${LD_LIBRARY_PATH:-}"
export OMP_PLACES=cores OMP_PROC_BIND=close
mkdir "$out"
g++ -std=c++17 -O3 -ffp-contract=fast -march=native -fopenmp \
    -I"$src/ggml/src/ggml-cpu" -I"$src/ggml/include" "$here/bench-mirror.cpp" \
    -L"$build/bin" -lggml-base -ldl -o "$out/bench-mirror"
for i in 1 2 3; do
    taskset -c "${CHECK_CORES:-34-47}" "$out/bench-mirror" > "$out/adapt-$i.csv"
done
# Reuse the CPU oracle in the standard projection test, selecting the wider
# graph only in this new process. No changes to the project checkout.
python3 - "$root/tensor/check-ab.cpp" "$out/ab.cpp" <<'PY'
import sys
from pathlib import Path
s = Path(sys.argv[1]).read_text()
needle = "    auto api = get();"
if s.count(needle) != 1:
    raise ValueError("the upstream check has changed")
s = s.replace(needle, '''    auto set=(void(*)(int))dlsym(h,"s4_progress_config");
    if(!set)return 8;
    set(getenv("WIDE_RECORD")?65536:0);
    auto api = get();''')
Path(sys.argv[2]).write_text(s)
PY
g++ -O3 -std=c++17 -march=native -I"$root/tensor" "$out/ab.cpp" -L"$build/bin" \
    -lggml-cpu -ldl -o "$out/check-ab"
export S4_DECODE_GRAPH=1
for i in 0 1 1 0; do
    if ((i)); then export WIDE_RECORD=1; else unset WIDE_RECORD; fi
    echo "graph=$i" >> "$out/dense.log"
    "$out/check-ab" "$S4_HYBRID_LIB" >> "$out/dense.log"
done
