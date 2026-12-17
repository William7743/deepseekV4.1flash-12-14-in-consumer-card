#!/usr/bin/env bash
# Apply one version to the speculative implementation from the balanced build.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$(cd "${1:?Patched llama.cpp checkout}" && pwd)"
case "${2:-short}" in
    short) variant=short; after=0acd3d4f59e0802e531cd4f8858da31f06c08121a61c4312358bd3edb2f45658 ;;
    extended) variant=extended; after=107b07e90a0565745f2c624e1ba961059eb385535b548daedb892018d27db053 ;;
    *) echo 'Choose short or extended' >&2; exit 2 ;;
esac
cd "$src"
before=1cfde162d84d10ff4ba1f7b9f6013a4d789f56612813eb83a8b00fb8ee640453
echo "$before  common/speculative.cpp" |sha256sum -c -
[[ ! -e common/s4-history.h && ! -L common/s4-history.h ]]
git apply --no-index --check "$here/$variant/history.patch"
git apply --no-index "$here/$variant/history.patch"
cp -n "$here/$variant/s4-history.h" common/s4-history.h
echo "$after  common/speculative.cpp" |sha256sum -c -
cmp common/s4-history.h "$here/$variant/s4-history.h"
