#!/usr/bin/env bash
# Run on a fresh copy immediately after the continuation CPU and model changes.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$(cd "${1:?Use a separate continuation checkout}" && pwd)"
cpu="$src/ggml/src/ggml-cpu"
test -r "$cpu/s4-cont-persist.h" && test ! -e "$cpu/s4-embed-rows.h"
grep -q S4_AGENT_TAIL "$src/tools/server/server-context.cpp"
if grep -q 'S4_WIDTH_PATH' "$src/common/speculative.cpp"; then
    echo 'Start from the original draft source at the pinned commit' >&2
    exit 2
fi
for p in "$here/../residency/lab-cpu.patch" "$here/runtime.patch"; do
    git -C "$src" apply --no-index --check "$p"
    git -C "$src" apply --no-index "$p"
done
cp -n "$here/s4-embed-rows.h" "$cpu/"
cmp "$here/s4-embed-rows.h" "$cpu/s4-embed-rows.h"
grep -q 's4_dispatch_start' "$src/tools/server/server-context.cpp"
grep -q 'S4_MIXED_WORKLOAD' "$src/common/speculative.cpp"
grep -q 'S4_LAZY_ZERO' "$src/ggml/src/ggml-backend.cpp"
echo 'Adaptive CPU, server, model and draft changes applied'
