# Reproducing the 1214 single-slot decode build

The two patches apply to different source trees. [decode.patch](decode.patch) applies to llama.cpp **after** the repository's pinned tensor patches and headers. [graphs.patch](graphs.patch) applies to the projection library **in this repository**. The script below builds the second patch in scratch space. The vocabulary head and baseline launcher stay unchanged. The published files contain no weights, session snapshots or server binaries.

## Build and check

Use a separate clone of this project on Linux, a fresh source checkout and a new build directory. The tested host used AVX-512 VNNI, MUSA 5.2, one mp_22 S4000 with 48 GiB, a 100 GiB host limit and 14 workers. Follow the [prerequisites and weight guide](../../docs/reproduce.md). Run these commands at the root of this repository. Pick a CPU set on the NUMA node holding the weight pages. CPU IDs 32–63 refer to the test server only.

```bash
set -euo pipefail
export MUSA_HOME=/usr/local/musa
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
src="$PWD/vendor/decode-llama"
export BUILD_DIR="$PWD/build-tensor"
git clone https://github.com/ggml-org/llama.cpp.git "$src"
git -C "$src" checkout --detach 1f073164f92910765f9d4bbb1813af7b911f0d12
bash tensor/build.sh "$src" "$BUILD_DIR"
git -C "$src" apply --check "$PWD/experiments/decode/decode.patch"
git -C "$src" apply "$PWD/experiments/decode/decode.patch"
cmake --build "$BUILD_DIR" --target llama-server -j 8
bash experiments/decode/build-graphs.sh "$PWD/tensor/libs4decode.so"
bash experiments/decode/check.sh "$src" "$BUILD_DIR" "$PWD/tensor/libs4decode.so"
```

The [CPU test](../../tensor/check-many.c) uses the patched header from the llama.cpp checkout, extending the loop to one through six positions for both 5,120 and 2,304 input channels. The [projection test](../../tensor/check-ab.cpp) runs the linked A → B path with and without replay. Check every mismatch count. These tests exercise the dot and linked projection implementations. They do not prove equivalence of the entire model on arbitrary inputs.

## Serve and validate

These instructions leave the original library in place. Copy the launcher next to it and change just its projection library selection. Set MODEL and DRAFT to the [original first shard and BF16 draft](../../docs/reproduce.md#2-weights). Keep one service on the selected loopback port.

```bash
test ! -e tensor/serve-decode.sh
sed 's|/libs4tensor.so|/libs4decode.so|g' tensor/serve.sh > tensor/serve-decode.sh
export LEAN_PACK=1 THREADS=14 S4_SPLIT_SLOTS=3450 S4_SPLIT_PERCENT=67
export S4_DECODE=1 S4_DECODE_QUERY=1 S4_DECODE_ROWS=1 S4_DECODE_GRAPH=1
export PORT=18081
bash tensor/serve-decode.sh tensor-engram
```

In a second shell, use a dedicated idle server. Save to new paths and pass the actual llama-server process ID to measure reads.

```bash
: "${SERVER_PID:?Set SERVER_PID to the test server PID}"
mkdir -p results/decode
python3 scripts/bench.py --port 18081 --server-pid "$SERVER_PID" --rounds 5 --out results/decode/short.jsonl
python3 scripts/extended.py --port 18081 --server-pid "$SERVER_PID" --rounds 6 --out results/decode/code.jsonl
python3 scripts/heldout.py --port 18081 --out results/decode/heldout.jsonl
```

All four switches test for the presence of an environment variable. Use `unset` to disable them. Run the original tensor launcher with its own original build for an exact rollback. To collect a diagnostic trace in a separate copy, apply [the trace patch and recorder](../mupti/README.md) after the CPU patch. Disable graph replay when reproducing the original six captures. Production runs include no trace recorder, runtime selection file or numerical shadow checks.

## What runs

- `S4_DECODE` packs Q8_K inputs for multiple Q2_K dots, shares a queue across CPU gate/up jobs, splits file read hints and shares loads in attention, residual mixing and the indexer. The optimized attention path requires shared F16 K/V storage. It preserves the FP32 reduction and online softmax sequence. Shape and layout checks guard the specialized paths.
- `S4_DECODE_QUERY` runs the small 1,280 × 4,096 index projection on the CPU, retaining the original 16-way reduction on the first 1,440 rows. It requires the tested query split.
- `S4_DECODE_ROWS` assigns 512-element attention repeat, F32→F16 copy and concatenation rows across CPU workers.
- `S4_DECODE_GRAPH` captures MUSA submissions for two or three positions on the linked, standalone and shared projection streams. Each replay uses newly packed inputs. A key combines device weight addresses and width. Buffers stay fixed during the model lifetime. The code synchronizes and destroys graph executables before releasing the corresponding weights or scratch storage. Other widths use ordinary submission.

[Offline checks and client results](../../docs/decode-release.md) · [Optimization history](../../docs/decode-tuning.md) · [Moore Threads trace workflow](../mupti/README.md)
