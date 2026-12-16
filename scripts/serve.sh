#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
build="${BUILD_DIR:-$root/build}"
export LD_LIBRARY_PATH="$build/bin:$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
: "${MODEL:?Set MODEL to the first of the six Q2_K_S GGUF shards}"
test -f "$MODEL"
profile="${1:-smooth}"
alias_name=DeepSeek-V4.1-Flash-1214-Q2_K_S
threads="${THREADS:-14}"
export LLAMA_SKIP_PREFETCH=1 S4000_Q2_REFERENCE=1 GGML_CUDA_DISABLE_FUSION=1 GGML_CUDA_NO_PINNED=1
unset S4_BRIDGE_LIB S4_BRIDGE_SCOPE S4_PACK_Q8 S4_PACK_MULTI S4_Q8_DENSE S4_AHEAD S4_Q2_WARP
cpu=()
placement=(--override-tensor 'output\.weight=MUSA0')
spec=()
if [[ "${PREFIX_CHECKPOINT:-1}" = 1 ]]; then
    export S4000_ADAPTIVE_PREFIX=1
else
    unset S4000_ADAPTIVE_PREFIX
fi
case "$profile" in
  baseline|affinity)
    placement=(--override-tensor '(output|blk\.(3[0-9])\.ffn_(up|gate|down)_exps)\.weight=MUSA0')
    ;;
  smooth|fast|draft5|confidence|bridge)
    export S4_PACK_Q8=1 S4_PACK_MULTI=1 S4_AHEAD=1
    ;;
  *) echo 'Expected baseline, affinity, smooth, fast, draft5, confidence or bridge' >&2; exit 2 ;;
esac
if [[ "$profile" != baseline ]]; then
    cpu=(taskset -c "${CPU_LIST:-32-63}")
fi
if [[ "$profile" == fast || "$profile" == draft5 || "$profile" == confidence || "$profile" == bridge ]]; then
    : "${DRAFT:?Set DRAFT to the pinned 1214 DSpark BF16 GGUF}"
    test -f "$DRAFT"
    export S4_Q8_DENSE=1
    limit=2
    if [[ "$profile" == draft5 || "$profile" == confidence ]]; then limit=5; fi
    spec=(--spec-type draft-dspark --spec-draft-model "$DRAFT" --spec-draft-device none
          --spec-draft-ngl 0 --spec-draft-n-max "$limit" --spec-draft-sampling greedy
          --spec-draft-threads "$threads")
    if [[ "$profile" == confidence ]]; then spec+=(--spec-draft-p-min 0.60); fi
fi
if [[ "$profile" == bridge ]]; then
    placement=()
    export S4_BRIDGE_LIB="$root/bridge/libs4bridge.so" S4_BRIDGE_SCOPE="${SCOPE:-0}"
    test -f "$S4_BRIDGE_LIB"
fi
exec "${cpu[@]}" "$build/bin/llama-server" --model "$MODEL" --alias "$alias_name" \
    --device MUSA0 --gpu-layers 0 "${placement[@]}" --no-op-offload --no-kv-offload \
    --moe-cache-mib 0 --fit off --no-repack --no-host --load-mode mmap --lazy-mode on \
    --no-warmup --ctx-size 1048576 --parallel 1 --batch-size 512 --ubatch-size 512 \
    --threads "$threads" --threads-batch "$threads" --flash-attn on --cache-prompt \
    --cache-ram 2048 --reasoning off --no-webui --offline --host 127.0.0.1 \
    --port "${PORT:-18081}" "${spec[@]}"
