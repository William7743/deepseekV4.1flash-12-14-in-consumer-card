#!/usr/bin/env bash
# One immutable 1214 GGUF, one loopback slot, one mp_22 device.
set -euo pipefail
umask 077
root="$(cd "$(dirname "$0")/.." && pwd)"
build="${BUILD_DIR:-$root/build-tensor}"
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export LD_LIBRARY_PATH="$build/bin:$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
: "${MODEL:?Set MODEL to the first Q2_K_S GGUF shard}"
: "${DRAFT:?Set DRAFT to the 1214 DSpark BF16 GGUF}"
test -r "$MODEL" && test -r "$DRAFT" || exit 2
[[ -x "$build/bin/llama-server" ]] || { echo 'Run tensor/build.sh first.' >&2; exit 2; }
export S4_BRIDGE_LIB="$root/tensor/libs4head.so" S4_HYBRID_LIB="$root/tensor/libs4tensor.so"
test -r "$S4_BRIDGE_LIB" && test -r "$S4_HYBRID_LIB" || exit 2
if ! grep -aqF 'S4_MANY' "$build/bin/libggml-cpu.so.1" ||
   ! grep -aqF 'S4_ASYNC_SHARED' "$build/bin/libggml-cpu.so.1" ||
   ! grep -aqF 's4_release_model' "$build/bin/libllama.so.1" ||
   ! grep -aqF 's4_release_model' "$S4_HYBRID_LIB"; then
    echo 'Incompatible installation. Use the dedicated tensor build and libraries.' >&2
    exit 2
fi
export S4_PACK_Q8=1 S4_PACK_MULTI=1 S4_AHEAD=1 S4_Q8_DENSE=1 S4_BRIDGE_SCOPE=0
export S4_HC=1 S4_GROUP=1 S4_SPLIT=1 S4_SPLIT_MIN_VISITS=2 S4_SPLIT_VERBOSE=1
export S4_SPLIT_SLOTS="${S4_SPLIT_SLOTS:-3450}" S4_SPLIT_PERCENT="${S4_SPLIT_PERCENT:-67}"
export S4_ROWS_Q=60 S4_ROWS_A=0 S4_ROWS_B=0 S4_ROWS_S=0 S4_ROWS_VERBOSE=1
export S4_AB=1 S4_PAIR=1 S4_ASYNC_SHARED=1
unset S4_ROWS_ENGRAM S4_PREFETCH S4_MANY S4_SAFE_PREFILL S4_AVOID_IO S4_MM_CPU_ORDER S4_SPLIT_PLAN S4_ROWS_VERIFY S4_SPLIT_SHADOW S4_SHARED_VERIFY S4_CHECK_TILED S4_LEAN_PACK S4_WIDE S4_SEED_PER_LAYER S4_SEED_MIN_POS
case "${1:-tensor}" in
    tensor|tensor-engram) export S4_PREFETCH=1 S4_MANY=1 S4_SAFE_PREFILL=1 S4_AVOID_IO=1 S4_WIDE=1 S4_SEED_PER_LAYER=0 ;;
    compat) ;;
    compat-wide) export S4_SPLIT_PERCENT=54 S4_WIDE=1 S4_SEED_PER_LAYER=56 S4_SEED_MIN_POS=128 ;;
    cpu-order) export S4_MM_CPU_ORDER=1 S4_WIDE=1 S4_SEED_PER_LAYER=0 ;;
    tensor-wide|tensor-wide-engram) export S4_PREFETCH=1 S4_MANY=1 S4_AVOID_IO=1 S4_SPLIT_PERCENT=54 S4_WIDE=1 S4_SEED_PER_LAYER=56 S4_SEED_MIN_POS=128 ;;
    verify) export S4_MM_CPU_ORDER=1 S4_ROWS_VERIFY=1 S4_SHARED_VERIFY=1 S4_SPLIT_SHADOW=1 ;;
    *) echo 'Use tensor, tensor-engram, tensor-wide, tensor-wide-engram, compat, compat-wide, cpu-order or verify.' >&2; exit 2 ;;
esac
if [[ "${1:-tensor}" == *-engram ]]; then
    if ! grep -aqF 'S4_ROWS_ENGRAM' "$build/bin/libggml-cpu.so.1"; then
        echo 'Rebuild using the engram CPU patch first.' >&2
        exit 2
    fi
    export S4_ROWS_ENGRAM=80
fi
if [[ "${LEAN_PACK:-0}" == 1 ]]; then export S4_LEAN_PACK=1; fi
if ! [[ "$S4_SPLIT_SLOTS" =~ ^[1-9][0-9]*$ && "$S4_SPLIT_PERCENT" =~ ^[1-9][0-9]*$ && "$S4_ROWS_Q" =~ ^[0-9]+$ ]] ||
    (( S4_SPLIT_SLOTS > 3450 || S4_SPLIT_PERCENT > 100 || S4_ROWS_Q > 100 )); then
    echo 'Invalid cache or row split.' >&2
    exit 2
fi
export S4000_ADAPTIVE_PREFIX=1 LLAMA_SKIP_PREFETCH=1 S4000_Q2_REFERENCE=1 GGML_CUDA_DISABLE_FUSION=1 GGML_CUDA_NO_PINNED=1
t="${THREADS:-14}"
slots=()
if [[ -n "${SLOT_DIR:-}" ]]; then
    test -d "$SLOT_DIR"
    slots=(--slot-save-path "$SLOT_DIR")
fi
exec taskset -c "${CPU_LIST:-32-63}" "$build/bin/llama-server" \
    --model "$MODEL" --alias DeepSeek-V4.1-Flash-1214-Q2_K_S \
    --device MUSA0 --gpu-layers 0 --no-op-offload --no-kv-offload --moe-cache-mib 0 --fit off \
    --no-repack --no-host --load-mode mmap --lazy-mode on --no-warmup \
    --ctx-size 1048576 --parallel 1 --batch-size 512 --ubatch-size 512 --threads "$t" --threads-batch "$t" \
    --spec-type draft-dspark --spec-draft-model "$DRAFT" --spec-draft-device none --spec-draft-ngl 0 \
    --spec-draft-n-max 2 --spec-draft-sampling greedy --spec-draft-threads "$t" \
    --flash-attn on --cache-prompt --cache-ram 2048 "${slots[@]}" \
    --reasoning off --no-webui --offline --host 127.0.0.1 --port "${PORT:-18081}"
