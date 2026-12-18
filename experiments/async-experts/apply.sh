#!/usr/bin/env bash
# Apply only to a fresh, checked routed-flow host build. Reject stale or mixed inputs.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "${1:?Select the prepared source directory}"
part="${2:-host}"
[[ "$part" == host || "$part" == confidence ]] || exit 2
pattern='^(ggml/src/ggml-cpu/|common/)'
list="$here/$part.txt"

verify_files() {
    local stage="$1" file old new
    while read -r file old new; do
        [[ "$file" =~ $pattern ]] || continue
        if [[ $stage == after ]]; then
            echo "$new  $file" | sha256sum -c -
        elif [[ $old == new ]]; then
            [[ ! -e "$file" && ! -L "$file" ]]
            echo "$new  $here/${file##*/}" | sha256sum -c -
        else
            echo "$old  $file" | sha256sum -c -
        fi
    done <"$list"
}
verify_files before
git apply --no-index --check "$here/$part.patch"
git apply --no-index "$here/$part.patch"
while read -r file old new; do
    if [[ "$file" =~ $pattern && $old == new ]]; then
        cp -n "$here/${file##*/}" "$file"
    fi
done <"$list"
verify_files after
