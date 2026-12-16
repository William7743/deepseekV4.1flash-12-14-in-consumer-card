#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
src="${1:?Usage: tensor/build.sh /path/to/fresh/pinned/llama.cpp [new-build-dir]}"
out="${2:-$root/build-tensor}"
if [[ -e "$out/CMakeCache.txt" ]]; then
    echo 'Select a new build directory to keep the existing binaries intact.' >&2
    exit 2
fi
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]] ||
    ! grep -qw avx512_vnni /proc/cpuinfo; then
    echo 'This profile requires Linux x86-64 with AVX-512 VNNI.' >&2
    exit 2
fi
TENSOR_BUILD=1 bash "$root/scripts/build.sh" "$src" "$out"
bash "$root/tensor/compile.sh"
