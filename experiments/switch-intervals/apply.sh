#!/usr/bin/env bash
# Apply only to a fresh, checked lookahead build. Reject stale or mixed inputs.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "${1:?Select the prepared source directory}"
case "${2:-host}" in
    host) part=host; pattern='^(ggml/src/ggml-cpu/|tools/server/)' ;;
    device) part=device; pattern='^tensor/' ;;
    *) echo "Select host or device" >&2; exit 2 ;;
esac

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
    done <"$here/fingerprints.txt"
}
verify_files before
git apply --no-index --check "$here/$part.patch"
git apply --no-index "$here/$part.patch"
while read -r file old new; do
    if [[ "$file" =~ $pattern && $old == new ]]; then
        cp -n "$here/${file##*/}" "$file"
    fi
done <"$here/fingerprints.txt"
verify_files after
