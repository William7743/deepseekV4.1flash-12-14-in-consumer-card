# Following one DeepSeek verification pass with muPTI

We used the Moore Threads **muPTI 1.3.0 Activity API** bundled with MUSA 5.2 on the S4000. The machine did not have the standalone Moore Perf System CLI. The [recorder](record.cpp) registers native callbacks for GPU kernels, runtime and driver calls, copies, memory sets and synchronization. The CPU lead thread records GGML operator boundaries using the same `muptiGetTimestamp` clock. See the [Moore Threads muPTI developer guide](https://docs.mthreads.com/en/musa-sdk/musa-sdk-doc-online/toolkits/mupti/).

## From a trace to a change

1. **Check the collector.** A [small program](test.mu) launched ten known kernels and two copies. All ten kernels appeared. One copy had unusable timestamps. The reader counts invalid intervals separately. A successful flush alone cannot validate the timestamps.
2. **Capture a warm X/Y pair.** Alternate the 34-token prompts, generate 32 tokens each and disable prefix reuse. Use the [same client](../../scripts/bench.py) at temperature zero. Run a second pair after changing only the small index projection. Each comparison pair uses the same process, 14 CPU workers, a 60% query split, a 67% expert assignment target and the original Q2_K_S weights and BF16 draft. All eight traced replies had zero process reads and matched the archived output hashes, counts and draft acceptances.
3. **Find the small launch chain.** In eight layers per target graph the 1280 × 4096 index projection sent 2,464 output rows to the GPU. It staged the input, launched two matrix kernels and waited. Reuse the packed CPU rows instead. For the leading 1,440 rows, reproduce the GPU reduction across 16 partial sums. The other rows keep their original FP32 accumulation order. Shadow runs compared the former device rows element by element.
4. **Line up the host and device again.** The small projection dropped from 231.77 to 64.18 µs per call (median of 216 calls per capture). There were exactly 24 fewer kernel launches and eight fewer stream waits in every measured graph. The next trace showed another 6.09 ms in repeat, conversion and concatenation operations on the host.
5. **Split the memory work.** In a second process, compare the new CPU projection with and without parallel handling of 512-element attention rows. Each worker copies adjacent rows. The contiguous F32-to-F16 conversion uses vector instructions with the original rounding. The repeat, copy and concatenate outputs were checked byte for byte during diagnostic warm-up. Their combined operator time fell from 6.224 to 1.398 ms. The device launch counts stayed constant.
6. **Disable tracing before measuring throughput.** Stop recording at the next graph boundary, drain the output buffers and discard the transition request. Change only the algorithm between subsequent requests. Use client timestamps for the [decode measurements](../../docs/decode-tuning.md). A profiled target graph excludes the draft and does not describe one token of visible output.

## What the four captures contain

Each row below averages **27 three-position target graphs** in one X/Y pair. The two four-position graphs, prefill and draft are excluded. The two process pairs are independent. The operator column for the index query sums eight occurrences per graph. Movement sums all CPU REPEAT, CPY and CONCAT markers. Times in different columns can overlap.

| Capture | Change within process | GPU launches | Stream waits | Query | Movement | Runtime wait | GPU interval union | Whole graph |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [1](../../measurements/mupti/trace-1.csv) | A · split index projection | 630 | 211 | 1.95 ms | 6.33 ms | 40.93 ms | 35.25 ms | 119.85 ms |
| [2](../../measurements/mupti/trace-2.csv) | A · index projection on CPU | 606 | 203 | 0.52 ms | 6.09 ms | 39.23 ms | 34.77 ms | 115.22 ms |
| [3](../../measurements/mupti/trace-3.csv) | B · index projection on CPU | 606 | 203 | 0.53 ms | 6.22 ms | 39.08 ms | 34.74 ms | 115.76 ms |
| [4](../../measurements/mupti/trace-4.csv) | B · also parallelize row copies | 606 | 203 | 0.56 ms | 1.40 ms | 39.21 ms | 34.77 ms | 111.42 ms |

The [four capture summaries](../../measurements/mupti/captures.csv) contain 252,876 activity records in total. The collector reported zero dropped records and the reader found no invalid intervals in these four files. All selected kernels matched runtime launch IDs. The measured decode window had no explicit memcpy records. Kernels also read and write mapped buffers, so this does not imply zero host-device traffic.

Some successive kernel names on the same stream share an identical time interval. We take the union of device intervals clipped to the graph boundaries. These timestamps cannot establish an exclusive duration for each of those kernels. CPU synchronization includes time while the device works. Never add wait time to GPU time or interpret the difference between graph and device time as pure idle time.

### Inspect one layer

Open the small Trace Event JSON excerpts in a trace viewer. Each uses relative microseconds, a synthetic process ID and separate CPU, runtime and GPU tracks. We chose graph 8, the first three-position target graph in X, and layer 2 in every capture. The interval begins at the query A projection and ends after the linked attention output. Identical GPU intervals are grouped and retain their launch count. The excerpts omit the prompt, output text, absolute timestamps and host process identifiers.

[Split query](../../measurements/mupti/layer-1.json) · [CPU query](../../measurements/mupti/layer-2.json) · [Before row changes](../../measurements/mupti/layer-3.json) · [After row changes](../../measurements/mupti/layer-4.json)

### Verify the published numbers offline

```bash
python3 analysis/mupti_summary.py
python3 -m unittest discover -s analysis
```

The [offline verifier](../../analysis/mupti_summary.py) checks the per-graph counts, merged times, per-layer query times, event excerpts and reply identities. The public files contain the summaries and selected spans. Full local traces stay on the test host.

## Collect a new trace on the S4000

Use a dedicated, single-slot diagnostic process. Start with the [tensor build](../../tensor/README.md) in a separate checkout of the pinned llama.cpp revision. This hook is diagnostic code. It is separate from the serving optimization. The original tests used an in-process switch to select both algorithm and capture number. This standalone hook selects just the capture number from a file. Use the same algorithm in each build you want to inspect.

From the experiment repository, set `SRC` to the already patched llama.cpp source and `BUILD_DIR` to its diagnostic build. Set `MODEL` and `DRAFT` as in the tensor instructions.

```bash
export MUSA_HOME=/usr/local/musa
export T70_MUPTI_DIR="$(mktemp -d)"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
bash experiments/mupti/build.sh
cp experiments/mupti/librecord.so "$T70_MUPTI_DIR/"
LD_LIBRARY_PATH="$T70_MUPTI_DIR:$LD_LIBRARY_PATH" experiments/mupti/test "$T70_MUPTI_DIR/smoke.tsv"
git -C "$SRC" apply --check "$PWD/experiments/mupti/trace.patch"
git -C "$SRC" apply "$PWD/experiments/mupti/trace.patch"
cp experiments/mupti/bridge.h "$SRC/ggml/src/ggml-cpu/t70-trace.h"
cmake --build "$BUILD_DIR" --target llama-server -j 8
export PORT=18082 LEAN_PACK=1
bash tensor/serve.sh tensor-engram > "$T70_MUPTI_DIR/server.log" 2>&1 &
pid=$!
```

After the health endpoint is ready, run the following in the same shell. Use a new positive capture ID for each pair. Files are created exclusively. Switch only when no other user is running requests. A zero ID ends capture on the next graph, so a drain request is necessary.

```bash
d="$T70_MUPTI_DIR"
python3 scripts/bench.py --port "$PORT" --server-pid "$pid" --rounds 6 --out "$d/warm.jsonl"
echo 1 > "$d/control.next" && mv "$d/control.next" "$d/control"
python3 scripts/bench.py --port "$PORT" --server-pid "$pid" --rounds 1 --out "$d/traced.jsonl"
echo 0 > "$d/control.next" && mv "$d/control.next" "$d/control"
python3 scripts/bench.py --port "$PORT" --server-pid "$pid" --rounds 1 --out "$d/drain.jsonl"
grep 'muPTI records' "$d/server.log"
python3 experiments/mupti/read_trace.py "$d/run-1" --csv "$d/graphs.csv"
python3 experiments/mupti/excerpt.py "$d/run-1" "$d/layer.json"
python3 scripts/bench.py --port "$PORT" --server-pid "$pid" --rounds 4 --out "$d/untraced.jsonl"
```

The graph selector uses the pinned model's 4,993-node target graph and reads the verification width from the query projection. Check the printed graph inventory on other builds. A trace with missing kernel records, a failed shadow comparison, nonzero drop count or changed text must be investigated before drawing a performance conclusion.

## Why the first coding reply took longer

After the short questions we captured the first 55-in, 128-out coding request (run 5), allowed one unprofiled request for the recorder to drain, then captured the same coding request again (run 6). Both used mode 503 with graph replay disabled. Both returned identical text, proposed 101 tokens and accepted 76. The service reused zero prompt tokens. "First" here means the first request after a workload change. We did not flush the machine's page cache.

| Per capture or per target graph | First | Warm |
|---|---:|---:|
| Recorded activities, all graph types | 101,408 | 101,404 |
| Process storage reads before first content | 9.87 GB | 0 GB |
| Process storage reads during decode | 26.28 GB | 0 GB |
| Mean target graph wall time | 450.65 ms | 129.19 ms |
| Routed gate and paired up on the host timeline | 236.42 ms | 26.18 ms |
| Routed down on the host timeline | 119.13 ms | 18.03 ms |
| Union of recorded device intervals | 31.13 ms | 31.17 ms |
| Host time in stream synchronization | 33.91 ms | 33.78 ms |

Each timing row covers 50 matched three-position target graphs. Graph 89 has 602 kernels and 201 waits in both traces. The other 49 have 606 and 203. All selected kernels have a launch correlation. There were zero dropped, invalid or error records. The host spans include waits and can overlap the GPU. Never add the host and GPU rows. The two routed spans account for about 311 of the 321 ms difference in mean graph time. Reads come from process I/O counters sampled by the client. They do not identify individual page faults. The timing and byte counts point to weight residency as the first issue to investigate when prompts change.

See the [activity counts](../../measurements/mupti/coding.csv), [first](../../measurements/mupti/trace-5.csv) and [warm](../../measurements/mupti/trace-6.csv) per-graph rows and [client stream events](../../measurements/decode/followup/graph-code.jsonl). Run `python3 analysis/decode_graphs.py` from the repository root. For token speed use the twelve following untraced replies. The capture and drain calls are excluded.
