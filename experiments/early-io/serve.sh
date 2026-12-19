#!/usr/bin/env bash
# Dedicated, disposable replica only. The original service launcher stays unchanged.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cpu="${BUILD_DIR:?Set BUILD_DIR}/bin/libggml-cpu.so.1"
gpu="$here/../../tensor/libs4agent-prefill.so"
grep -aqF S4_ROUTE68 "$BUILD_DIR/bin/libllama.so.1"
grep -aqF E68_EARLY "$cpu"
grep -aqF s68_cpu_only "$gpu"
export ROUTED_FLOW_MODE=pass-cost PASS_COST_MODE=adaptive PASS_SCORE_SELECTOR=current
export S4_ROUTE68=1 E68_EARLY=0 E69_ASYNC=0
unset S4_ROUTE68_CHECK
case "${READ_TIMING:-normal}" in
  normal) ;;
  earlier) export E68_EARLY=1 ;;
  helpers)
    grep -aqF E69_ASYNC "$cpu"
    export E68_EARLY=1 E69_ASYNC=1 ;;
  *) echo "Choose normal, earlier or helpers" >&2; exit 2 ;;
esac
if [[ "${READ_CHECK:-0}" == 1 ]]; then
    export S4_ROUTE68_CHECK=1
    export PASS_COST_MODE=verify-early
fi
exec bash "$here/../routed-flow/serve.sh"
