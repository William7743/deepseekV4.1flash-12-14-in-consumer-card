#!/usr/bin/env bash
# Apply after the four base patches. The optional path is isolated to GGML CPU.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$(cd "${1:?Usage: hybrid/build.sh /path/to/patched/llama.cpp [build-directory]}" && pwd)"
build="${2:-$here/../build}"
cpu="$src/ggml/src/ggml-cpu"
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]] ||
    ! grep -qw avx512_vnni /proc/cpuinfo; then
    echo 'The hybrid path requires Linux x86-64 with AVX-512 VNNI.' >&2
    exit 2
fi
if [[ "$(git -C "$src" rev-parse HEAD)" != 1f073164f92910765f9d4bbb1813af7b911f0d12 ]] ||
    [[ ! -f "$build/CMakeCache.txt" ]]; then
    echo 'Apply the pinned base build with scripts/build.sh first.' >&2
    exit 2
fi
if ! grep -Fqx "CMAKE_HOME_DIRECTORY:INTERNAL=$src" "$build/CMakeCache.txt"; then
    echo 'The CMake directory and source checkout do not match.' >&2
    exit 2
fi
patches=()
for patch in "$here/cpu.patch" "$here/lifetime.patch"; do
    if git -C "$src" apply --check "$patch" 2>/dev/null; then
        patches+=("$patch")
    elif ! git -C "$src" apply --reverse --check "$patch" 2>/dev/null; then
        echo "Source does not match the expected base or an applied $patch" >&2
        exit 2
    fi
done
for h in s4-loader.h s4-hc.h s4-hybrid.h; do
    if [[ -e "$cpu/$h" ]] && ! cmp -s "$here/$h" "$cpu/$h"; then
        echo "Refusing to overwrite a different $cpu/$h" >&2
        exit 2
    fi
done
bash "$here/compile.sh"
for h in s4-loader.h s4-hc.h s4-hybrid.h; do
    if [[ ! -e "$cpu/$h" ]]; then cp "$here/$h" "$cpu/$h"; fi
done
for patch in "${patches[@]}"; do git -C "$src" apply "$patch"; done
cmake --build "$build" --target llama-server -j "${JOBS:-6}"
"$build/bin/llama-server" --list-devices
