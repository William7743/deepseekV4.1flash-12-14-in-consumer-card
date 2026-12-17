# Reproduce the single-slot continuation tests

All commands run from the root of this repository on the Linux test host. The measured build used a 48 GiB MTT S4000, MUSA 5.2, a 100 GiB host limit, 14 CPU workers and one slot. Keep the original six 1214 Q2_K_S GGUF files and matching DSpark companion. See [weight and compiler prerequisites](../../docs/reproduce.md) and [measured results](../../docs/continuation.md). Use private scratch space for messages and slot snapshots.

## 1. Build once

Use a fresh source tree. The CPU patches depend on the tensor, decode and agent changes in the order below. The new device library is built in a temporary directory, leaving the other libraries intact.

```bash
set -euo pipefail
export MUSA_HOME=/usr/local/musa
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
src="$PWD/vendor/continuation-llama"
export BUILD_DIR="$PWD/build-continuation"
git clone https://github.com/ggml-org/llama.cpp.git "$src"
git -C "$src" checkout --detach 1f073164f92910765f9d4bbb1813af7b911f0d12
bash tensor/build.sh "$src" "$BUILD_DIR"
for f in experiments/decode/decode.patch experiments/agent/agent.patch experiments/agent/branch.patch; do
    git -C "$src" apply --check "$PWD/$f"
    git -C "$src" apply "$PWD/$f"
done
bash experiments/continuation/apply.sh "$src"
cmake --build "$BUILD_DIR" --target llama-server -j 8
bash experiments/continuation/build-device.sh "$PWD/tensor/libs4continuation.so"
bash experiments/decode/check.sh "$src" "$BUILD_DIR" "$PWD/tensor/libs4continuation.so"
```

## 2. Choose one profile before starting the service

Set `MODEL` and `DRAFT` to the two original absolute paths. Choose a CPU list on the card's NUMA node. The following example uses the measured CPU list. The service listens on loopback. Only a dedicated test instance should accept a mutable mode file or a slot restore.

```bash
umask 077
export PORT=18082 CPU_LIST=32-63
export SLOT_DIR="$PWD/results/private-slots"
mkdir -p "$SLOT_DIR"
export S4_PREFILL_POLICY=guarded
export S4_CONTINUATION=127
unset S4_CONTINUATION_CONTROL
bash experiments/continuation/serve.sh
```

- **guarded** keeps the existing CPU tile algorithm for prefill groups containing at least eight positions per expert. Shorter groups can still use the GPU. This matched the earlier short and coding checks on this host.
- **wide** keeps the prior long-session prefill policy. It reproduced the two previous short AgentX trace answers. Its hot and cold long-session answers varied. Compare modes within a policy.
- `S4_CONTINUATION=0` uses the previous dispatch paths in the same model graph. `127` enables all seven changes. Set `S4_CONTINUATION_TRACE=1` for diagnostic counters. The served model, context limit, two-proposal draft, 3,450 expert slots and 54% decode placement target are identical in both policies. The target can be exceeded to avoid fetching nonresident host pages.
- The optional lab file is for an isolated, single-graph process. To compare modes within one server, run the following **before** launching it. Use a fresh directory and keep its path and the server PID available to the client.

```bash
LAB="$(mktemp -d)"
export S4_CONTINUATION_CONTROL="$LAB/control"
printf '0 0 0\n' >"$S4_CONTINUATION_CONTROL"
bash experiments/continuation/serve.sh >"$LAB/server.log" 2>&1 &
PID=$!
echo "$PID $LAB"
```

Wait for `curl -fsS http://127.0.0.1:$PORT/health` to report a healthy service. Record the mode, PID and profile. The lab file is read at graph entry. Change it only between requests. The fixed deployment omits that file and its synchronization.

## 3. Measure one long continuation

The [long-input generator](../../scripts/agentx_long_inputs.py) uses the [pinned public corpus and tokenizer](../../docs/agent-ttot.md#reproduce-and-check) with AIPerf 0.15.0. Store the exact input artifact and snapshot privately. The original long context can take tens of minutes to prepare. Reuse a trusted, compatible local snapshot when available. A 1,048,576-token allocation does not verify performance at that length.

```bash
python3 scripts/agentx_long_inputs.py --trace "$WEKA_ZST" --tokenizer "$TOKENIZER" --out "$LAB/cases"
CASE="$LAB/cases/long.private.jsonl"
python3 scripts/agentx_session.py --port "$PORT" --server-pid "$PID" --case "$CASE" --timing inspect
# Run the following preparation only if the private snapshot does not exist.
test ! -e "$SLOT_DIR/continuation.bin"
python3 scripts/agentx_session.py --port "$PORT" --server-pid "$PID" --case "$CASE" \
    --timing arrival --save continuation.bin --out "$LAB/preparation.jsonl"
```

Restore before each two-request trial. Start the second call only after the first body drains. The first two calls after a restart can differ from later calls. Measure them separately. The replay driver checks the number of content events, input and output lengths and prefix reuse. `--record-mismatch` retains differences for the offline filter. A changed cache count stops a fixed-cache comparison.

```bash
args=(--pid "$PID" --port "$PORT" --control-file "$S4_CONTINUATION_CONTROL"
      --workload archived --cases "$CASE" --slot "$SLOT_DIR/continuation.bin"
      --minimum 132270 --prompt 132227 --cached 132159 --record-mismatch)
python3 scripts/continuation.py "${args[@]}" --schedule 127,0,127,255 --out "$LAB/setup.jsonl"
python3 scripts/continuation.py "${args[@]}" --schedule 0,127,127,0,127,0,0,127 --out "$LAB/long.jsonl"
python3 analysis/continuation_pairs.py "$LAB/long.jsonl" --pairs
```

Mode 255 enables the seven paths and the extra shadow checks. It repeats selected computations, so its timings stay outside the comparison. The snapshot used in this study had 132,270 stored positions and four checkpoints. Recreating a snapshot from a different request sequence, build or template can change cache reuse. Check actual server usage.

## 4. Check small workloads separately

The short and code probes disable prompt reuse. Separate any preparations from the paired series. The [native scenario recipe](../../docs/agentx-matched.md) uses a warm-up and two overlapping profiling requests. Its admission window lasts one second in this experiment. The grace period drains streams already in flight. A 30-second window admitted another pair in one pilot.

```bash
python3 scripts/continuation.py --pid "$PID" --port "$PORT" --workload short --prompt 34 --cached 0 \
    --control-file "$S4_CONTINUATION_CONTROL" --schedule 0,127,127,0 --out "$LAB/short.jsonl"
python3 scripts/continuation.py --pid "$PID" --port "$PORT" --workload code --prompt 55 --cached 0 \
    --control-file "$S4_CONTINUATION_CONTROL" --schedule 0,127,127,0 --out "$LAB/code.jsonl"
# PAIRS, TOKENIZER and REFERENCE_JSON point to operator-owned local artifacts.
AGENTX_WINDOW_SECONDS=1 GREEDY=1 CAPTURE=1 OUT="$LAB/native" bash scripts/agentx.sh
```

To match the native comparison, export `REFERENCE_JSON` from the same AIPerf 0.15.0 reference run for all trials. Use a new `OUT` directory for each. Set the lab file's first integer while idle in order 127, 0, 0, 127, 0, 127, 127, 0. Validate every raw payload and reply digest using [compare_agentx.py](../../scripts/compare_agentx.py). The fixed benchmark ID is for this local cache-prefix experiment. The service never receives an archived answer.

## Enabled paths

| Bit | Code | Work saved |
|---:|---|---|
| 1 | [Selected keys](s4-cont-index.h) | Score the blocks retained by the model's own first top-k. Preserve the second mask and selection. |
| 2 | [KV packing](s4-cont-pack.h) | Copy into the final concatenation once when the intermediate is single-use and layouts do not overlap. |
| 4 | [Top-k](s4-cont-top.h) | Filter values below the heap cutoff, then visit candidates in the same order as the pinned libstdc++ routine. |
| 8 | [Host checks](s4-cont-persist.h) | Use the device key mirror at up to six query positions. |
| 16 | [Device storage](s4-cont-memory.cuh) | Also use it at seven through 128 query positions. Refresh changed ranges and hold the lock until all CPU readers finish. |
| 32 | [Sparse prefill](s4-cont-sp4.h) | Share the visibility pattern across heads while preserving the 64-column reduction tiles. |
| 64 | [Decode attention](s4-cont-panel.h) | Convert eight visible rows once per worker and share them across neighboring heads. |
| 128 | Verification | Recompute selected scores, copies, top-k and attention outputs on the host. Exclude these requests from timing. |

The implementation targets the pinned Linux, libstdc++, AVX-512 and mp_22 build. It relies on the model's candidate selection and one active graph. It does not modify GGUF weights. Keep previous binaries available and never expose a lab service or private slot path to untrusted callers.
