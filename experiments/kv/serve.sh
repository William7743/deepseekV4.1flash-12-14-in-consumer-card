#!/usr/bin/env bash
# Keep this server separate from other model processes. The client checks this directory.
set -euo pipefail
umask 077
ulimit -c 0
work="${1:?Pass a build directory created by prepare.py}"
export SLOT_DIR="${2:?Pass a new private directory for snapshots and logs}"
test -f "$work/variant"
test -r "${MODEL:?Absolute path to first GGUF shard}"
test -r "${DRAFT:?Absolute path to draft}"
mkdir "$SLOT_DIR"
SLOT_DIR="$(cd "$SLOT_DIR" && pwd)"
export SLOT_DIR
export LEAN_PACK=1 S4_SPLIT_PERCENT=67 S4_SPLIT_SLOTS=3450
export S4_KV_CONTROL="$SLOT_DIR/control" S4_KV_ENABLE=1 S4_KV_SPARE=32
export PORT="${PORT:-18082}"
echo '3 1 64' > "$S4_KV_CONTROL"
echo "$$" > "$SLOT_DIR/pid"
exec bash "$work/tensor/serve.sh" tensor-engram >"$SLOT_DIR/srv.log" 2>&1
