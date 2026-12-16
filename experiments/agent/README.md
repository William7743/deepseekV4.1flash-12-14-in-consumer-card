# AgentX prefill experiments

These patches extend the [decode build](../decode/README.md) for one S4000 and one CPU-backed KV slot. The production and test builds must have different paths. A test-only file exports internal operators for direct comparison. The long-context code keeps the existing attention mask, top-k choices, floating point accumulation order and stored weights. See the [input lengths, output hashes and timings](../../docs/agent-kernels.md).

## Build in a separate source checkout

Start after applying the tensor and decode patches to the pinned llama.cpp commit. The environment variables below have the same meaning as in the [decode guide](../decode/README.md). Work from the root of this repository. The scripts require a compiler with AVX-512 F, BW, DQ and VNNI support, an mp_22 MUSA compiler and the corresponding runtime.

```bash
: "${src:?Path to patched llama.cpp}"
: "${BUILD_DIR:?Path to the dedicated build}"
for patch in agent branch; do
    git -C "$src" apply --check "$PWD/experiments/agent/$patch.patch"
    git -C "$src" apply "$PWD/experiments/agent/$patch.patch"
done
cmake --build "$BUILD_DIR" --target llama-server -j 8
bash experiments/agent/build-index.sh "$PWD/tensor/libs4agent.so"
bash experiments/decode/check.sh "$src" "$BUILD_DIR" "$PWD/tensor/libs4agent.so"
```

The branch patch is optional. With `S4_AGENT_TAIL` unset it retains the normal checkpoint offsets. The server can recover the prefix only up to the last compatible checkpoint. The extra split can change floating point results, so compare a candidate and its control at the same batch size and with identical checkpoint parameters.

## Run the isolated comparisons

In a second, disposable copy of the patched source and its corresponding test build, append `check-hooks.inc` once. Use an idle test GPU. The script invokes the reference tiled attention and indexer in the same CPU library as the candidates. It compares every float and reports timings in milliseconds. GPU mode numbers in the CSV run one higher than kernel switch values. Set CHECK_CORES to 14 cores on the model's NUMA node.

```bash
: "${TEST_SRC:?Path to disposable patched sources}"
: "${TEST_BUILD:?Path to the separate test build}"
test "$TEST_SRC" != "$src" && test "$TEST_BUILD" != "$BUILD_DIR"
cat experiments/agent/check-hooks.inc >> "$TEST_SRC/ggml/src/ggml-cpu/ops.cpp"
cmake --build "$TEST_BUILD" --target ggml-cpu -j 4
CHECK_CORES=34-47 bash experiments/agent/check.sh "$TEST_SRC" "$TEST_BUILD" "$PWD/tensor/libs4agent.so"
```

The isolated attention checker has a null thread pool, so every worker validates the mask. In the server, workers validate disjoint rows and synchronize before deciding whether to use the normal full-width fallback. The checker includes nonbinary masks, fully hidden rows and a row with more than 640 visible keys. The indexer driver uses a contiguous or a strided key source and also exercises incomplete terminal groups.

## Serve and compare

Use the original target and draft paths, with access limited to loopback. Copy the launcher alongside the normal tensor launcher to keep its directory resolution intact.

```bash
test ! -e tensor/serve-agent.sh
sed -e 's|/libs4tensor.so|/libs4agent.so|g' \
    -e 's/--batch-size 512 --ubatch-size 512/--batch-size 16384 --ubatch-size 512 --ctx-checkpoints 4/' \
    -e 's/--host 127.0.0.1/--timeout 72000 --host 127.0.0.1/' \
    tensor/serve.sh > tensor/serve-agent.sh
export LEAN_PACK=1 THREADS=14 S4_SPLIT_SLOTS=3450 PORT=18081
export S4_DECODE=1 S4_DECODE_QUERY=1 S4_DECODE_ROWS=1 S4_DECODE_GRAPH=1
export S4_AGENT_TAIL=64 S4_SPARSE=1 S4_AGENT_INDEX=1
bash tensor/serve-agent.sh tensor-wide-engram
```

The service trace flag `S4_AGENT_TRACE=1` logs periodic indexer dimensions and GPU completion. For the control, unset S4_SPARSE and S4_AGENT_INDEX before launching a new process. For CPU-only index scoring with the new sparse attention kernel, enable S4_SPARSE and unset S4_AGENT_INDEX. These switches are checked by presence. The existing decode switches are independent.

Run [the client probes](../../docs/agent-ttot.md#reproduce-and-check) from a separate shell. Set server and client timeouts long enough for the complete prompt and every queued request. Use distinct output paths. Treat the saved requests, slot contents and unfiltered server logs as local data. The summary scripts take only the checked count, timing and digest records.
