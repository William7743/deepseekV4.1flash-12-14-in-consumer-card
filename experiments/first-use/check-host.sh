#!/usr/bin/env bash
# Compare two separate source trees on the VNNI host.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
old="$(cd "${1:?Use the original adaptive source tree}"/ggml/src/ggml-cpu && pwd)"
new="$(cd "${2:?Use the source with the first-use changes}"/ggml/src/ggml-cpu && pwd)"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
grep -q 'if(active>1)' "$new/s4-many.h"
# Reuse the two identical helpers preceding s4_vnni_multi.
sed -n '/^static inline .*void s4_vnni_multi/,$p' "$new/s4-many.h" |
    sed '/^#endif/d;s/s4_vnni_multi/e20_vnni/g;s/s4_vnni_many/e20_candidate/g' >"$work/candidate.h"
test -s "$work/candidate.h"
gcc -std=c17 -march=native -O3 -fopenmp -I"$old" -I"$work" "$here/check-dot.c" -o "$work/check"
OMP_NUM_THREADS=14 OMP_PROC_BIND=true OMP_PLACES=cores "$work/check"
if [[ -n "${SHARD_INPUT:-}" ]]; then
    gcc -std=gnu17 -O3 -fopenmp -I"$new" "$here/test-direct.c" -o "$work/direct" -ldl -pthread
    "$work/direct" "$SHARD_INPUT"
fi
