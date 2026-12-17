#!/usr/bin/env bash
# Apply only to a dedicated, already patched adaptive checkout.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$(cd "${1:?Path to the adaptive llama.cpp source tree}" && pwd)"
cpu="$src/ggml/src/ggml-cpu"
test -r "$cpu/s4-embed-rows.h"
grep -q S4_MIXED_WORKLOAD "$src/common/speculative.cpp"
for file in s4-io20.h s4-direct20.h s4-ready20.h; do
    test ! -e "$cpu/$file" && test -f "$here/$file" || exit 2
done
check() {
    local col=$1 actual expected
    while read -r path before after; do
        if [[ "$path" == tensor/* ]]; then continue; fi
        expected=$before
        if [[ "$col" == new ]]; then expected=$after; fi
        if [[ "$expected" == new ]]; then continue; fi
        actual="$(sha256sum "$src/$path" | cut -c1-64)"
        if [[ "$actual" != "$expected" ]]; then
            echo "Unexpected source digest at $path" >&2
            exit 2
        fi
    done <"$here/fingerprints.txt"
}
check old
git -C "$src" apply --no-index --check "$here/runtime.patch"
git -C "$src" apply --no-index "$here/runtime.patch"
cp -n "$here"/{s4-io20,s4-direct20,s4-ready20}.h "$cpu/"
check new
echo 'Verified first-use runtime sources'
