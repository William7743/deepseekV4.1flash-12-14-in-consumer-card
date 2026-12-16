#!/usr/bin/env bash
# Apply to a fresh checkout to avoid overwriting other llama.cpp changes.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
src="${1:?Usage: scripts/build.sh /path/to/clean/llama.cpp [build-directory]}"
build="${2:-$here/build}"
sha=1f073164f92910765f9d4bbb1813af7b911f0d12
if [[ "$(git -C "$src" rev-parse HEAD)" != "$sha" || -n "$(git -C "$src" status --porcelain)" ]]; then
    echo "Expected a clean llama.cpp checkout at $sha" >&2
    exit 2
fi
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
for p in "$here"/patches/000*.patch; do
    git -C "$src" apply --check "$p"
    git -C "$src" apply "$p"
done
if [[ "${TENSOR_BUILD:-0}" == 1 ]]; then
    for p in "$here/hybrid/cpu.patch" "$here/hybrid/lifetime.patch" "$here/tensor/cpu.patch" "$here/tensor/paging.patch" "$here/tensor/engram.patch" "$here/tensor/lean.patch"; do
        git -C "$src" apply --check "$p"
        git -C "$src" apply "$p"
    done
    cp "$here/hybrid/s4-loader.h" "$here/hybrid/s4-hc.h" "$here/tensor/s4-hybrid.h" "$here/tensor/s4-paging.h" "$here/tensor/s4-many.h" "$src/ggml/src/ggml-cpu/"
fi
cmake -S "$src" -B "$build" -G Ninja -DGGML_NATIVE=ON -DGGML_MUSA=ON \
    -DMUSA_ARCHITECTURES=22 -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_COMMIT="${sha:0:10}"
cmake --build "$build" --target llama-server -j "${JOBS:-8}"
"$build/bin/llama-server" --list-devices
