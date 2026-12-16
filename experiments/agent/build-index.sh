#!/usr/bin/env bash
# Use the pinned decode patch, then add the long-context index kernel.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:?Pass a new path for the candidate libs4tensor.so}"
[[ ! -e "$out" && -d "$(dirname "$out")" ]] || { echo "Expected a new output path" >&2; exit 2; }
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
# Use a private scratch directory outside the source checkout.
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT
mkdir -p "$scratch"/{tensor,hybrid,bridge}
cp "$root"/tensor/{q8.mu,rows.mu,experts.mu,tensor-q2.cuh,s4-hybrid.h} "$scratch/tensor/"
cp "$root"/bridge/s4-bridge.h "$scratch/bridge/"
cp "$root"/hybrid/q2.cuh "$scratch/hybrid/"
(
    cd "$scratch"
    git apply --no-index --check "$here/../decode/graphs.patch"
    git apply --no-index "$here/../decode/graphs.patch"
    git apply --no-index --check "$here/index.patch"
    git apply --no-index "$here/index.patch"
    cd tensor
    opts=(-O3 -Od3 -std=c++17 -x musa -mtgpu --cuda-gpu-arch=mp_22 -I"$MUSA_HOME/include" -fPIC)
    mcc "${opts[@]}" -c experts.mu -o experts.o
    mcc "${opts[@]}" -c rows.mu -o rows.o
    mcc "${opts[@]}" -c index.mu -o index.o
    g++ -shared -Wl,-z,defs -o candidate.so experts.o rows.o index.o -L"$MUSA_HOME/lib" -lmusart -pthread
)
cp -n "$scratch/tensor/candidate.so" "$out"
cmp "$scratch/tensor/candidate.so" "$out"
sha256sum "$out"
