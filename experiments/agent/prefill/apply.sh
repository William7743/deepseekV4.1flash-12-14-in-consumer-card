#!/usr/bin/env bash
# Run once on the verified balanced first-use sources, before building.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "${1:?Path to first-use llama.cpp or a temporary device build}" && pwd)"
part="${2:-host}"
case "$part" in
    host) prefix=ggml/src/ggml-cpu/ ;;
    device) prefix=tensor/ ;;
    *) echo 'Use host or device' >&2; exit 2 ;;
esac
check_files() {
    local stage="$1" relative before after expected
    while read -r relative before after; do
        [[ "$relative" = "$prefix"* ]] || continue
        expected="$before"
        if [[ "$stage" = after ]]; then expected="$after"; fi
        if [[ "$expected" = new ]]; then
            [[ ! -e "$relative" && ! -L "$relative" ]]
            echo "$after  $here/${relative##*/}" | sha256sum -c -
        else
            echo "$expected  $relative" | sha256sum -c -
        fi
    done <"$here/fingerprints.txt"
}
cd "$root"
check_files before
git apply --no-index --check "$here/$part.patch"
git apply --no-index "$here/$part.patch"
while read -r relative before after; do
    if [[ "$relative" = "$prefix"* && "$before" = new ]]; then
        cp -n "$here/${relative##*/}" "$relative"
    fi
done <"$here/fingerprints.txt"
check_files after
echo "Verified $part prefill sources"
