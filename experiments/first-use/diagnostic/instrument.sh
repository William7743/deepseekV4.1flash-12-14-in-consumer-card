#!/usr/bin/env bash
# Only on a disposable first-use checkout, before compiling the CPU library.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$(cd "${1:?Use a dedicated first-use tree}" && pwd)"
cpu="$src/ggml/src/ggml-cpu"
case "${FIRST_USE_VARIANT:-}" in
    overlap) change=overlap; header=e20-overlap.h ;;
    cycles) change=meter; header=e20.h ;;
    *) echo 'Choose FIRST_USE_VARIANT=overlap or cycles' >&2; exit 2 ;;
esac
test -f "$cpu/s4-ready20.h" && test ! -e "$cpu/e20-overlap.h" && test ! -e "$cpu/e20.h"
git -C "$src" apply --no-index --check "$here/$change.patch"
git -C "$src" apply --no-index "$here/$change.patch"
cp -n "$here/$header" "$cpu/"
cmp "$here/$header" "$cpu/$header"
