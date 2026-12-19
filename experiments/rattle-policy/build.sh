#!/usr/bin/env bash
# The output directory is new and belongs to an unprivileged user.
# CODE is the root of a clean, pinned Rattle checkout with AnTT already built.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath -e "${CODE:?Set CODE to the official Rattle checkout}")
rev=3237c1496bb7566637d2bacf51c67d8c984d4e56
[[ $(git -C "$src" rev-parse HEAD) == "$rev" ]]
[[ -z "$(git -C "$src" status --porcelain --untracked-files=no)" ]]
out=$(realpath "${1:?Specify a new work directory}")
mkdir "$out"
# Use paths without whitespace for the Stage 0 manifest.
if [[ $src$out =~ [[:space:]] ]]; then echo 'use paths without spaces' >&2; exit 1; fi
cp -R "$here"/{os,policy,guard} "$out/"
ln -s "$src" "$out/code"
export ANTT="$src/antt/target/release/antt" WORK="$out/work"
export JOBS="${JOBS:-10}" JOB_MEMORY="${JOB_MEMORY:-4}" RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-12}"
export ANTT_CACHE_DIR="$out/cache"
(cd "$out/guard" && "$ANTT" check --no-cache src) > "$out/proofs.log" 2>&1
cp -R "$out/guard" "$out/negative"
sed -i 's/999/998/g' "$out/negative/src/Lib.antt"
if (cd "$out/negative" && "$ANTT" check --no-cache src) > "$out/negative.log" 2>&1; then
    echo 'bad rounding unexpectedly accepted' >&2
    exit 1
fi
grep -q 'TacticRefused.*exact_keep' "$out/negative.log"
printf 'core %s/rattle/library/core/src/lib.rt\nos %s/os/src/lib.rt\npolicy %s/policy/src/main.rt os\n' \
    "$src" "$out" "$out" > "$out/crates"
cd "$src/rattle"
reference/stage0/stage0.sh --unproved "$out/crates" "$out/generator" > "$out/build.log" 2>&1
if grep -E '(skipped .* (policy|os)::|not compiled: (policy|os)::)' "$out/build.log"; then exit 1; fi
"$out/generator" > "$out/table.tmp"
python3 "$here/install74.py" "$out/table.tmp"
mv "$out/table.tmp" "$out/threshold.bin"
