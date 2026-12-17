#!/usr/bin/env bash
set -euo pipefail
: "${TOKENIZER:?Set TOKENIZER to the local tokenizer directory}"
: "${PAIRS:?Set PAIRS to the two local WEKA JSON excerpts}"
[[ "$(aiperf --version)" == 0.15.0 ]]
[[ "$(find "$PAIRS" -maxdepth 1 -name '*.json' | wc -l)" -eq 2 ]]
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
runner=(aiperf)
extras=()
window="${AGENTX_WINDOW_SECONDS:-30}"
if ! [[ "$window" =~ ^[1-9][0-9]*$ ]]; then
    echo "Use a positive integer for AGENTX_WINDOW_SECONDS" >&2
    exit 2
fi
if [[ "${CAPTURE:-0}" == 1 || -n "${REFERENCE_JSON:-}" ]]; then
    umask 077
    extras=(--export-level raw --no-export-outputs-json)
fi
if [[ "${GREEDY:-0}" == 1 ]]; then
    extras+=(--extra-inputs temperature:0.0 --extra-inputs seed:42)
fi
if [[ -n "${REFERENCE_JSON:-}" ]]; then
    runner=(python "$(dirname "$0")/pin_run.py" "$REFERENCE_JSON")
fi
out="${OUT:-results/agentx-$(date +%Y%m%d-%H%M%S)}"
timeout -k 30s -s INT 850s "${runner[@]}" profile "${extras[@]}" --scenario agentx --unsafe-override \
  --url "http://127.0.0.1:${PORT:-18081}" --endpoint-type chat \
  --model DeepSeek-V4.1-Flash-1214-Q2_K_S --tokenizer "$TOKENIZER" \
  --custom-dataset-type weka_trace --input-file "$PAIRS" \
  --weka-nested-timestamp-basis absolute --concurrency 1 \
  --warmup-requests-per-lane 1 --warmup-grace-period 360 \
  --max-context-length 65536 --benchmark-duration "$window" --benchmark-grace-period 360 \
  --request-timeout-seconds 360 --random-seed 42 --use-server-token-count \
  --ui simple --output-artifact-dir "$out"
