#!/usr/bin/env bash
# Run once, after applying the agent and branch patches in a fresh source tree.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$(cd "${1:?Expected a patched llama.cpp source directory}" && pwd)"
cpu="$src/ggml/src/ggml-cpu"
test -f "$cpu/s4-sparse.h" && test -f "$cpu/s4-agent-index.h"
test -f "$src/src/models/deepseek41.cpp"
for h in "$here"/s4-cont-*.h; do
    if [[ -e "$cpu/${h##*/}" ]]; then
        echo "Use a fresh agent source tree. Header already present." >&2
        exit 2
    fi
done
git -C "$src" apply --no-index --check "$here/cpu.patch"
git -C "$src" apply --no-index "$here/cpu.patch"
cp -n "$here"/s4-cont-*.h "$cpu/"
for h in "$here"/s4-cont-*.h; do
    cmp "$h" "$cpu/${h##*/}"
done
grep -q S4_CONTINUATION "$src/src/models/deepseek41.cpp"
echo "Applied continuation CPU and model changes"
