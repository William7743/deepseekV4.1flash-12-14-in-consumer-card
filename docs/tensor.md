# Routed experts and dense projections on one MTT S4000

This experiment keeps the DeepSeek V4.1 Flash 1214 Q2_K_S files, the BF16 DSpark draft and a single execution slot. At each step the draft proposes up to two tokens. The target verifies them. The router still selects six experts per position in each of 40 layers. We changed how those matrices are evaluated and which processor serves each selected group.

## Pick the right comparison

| Question | Where to look | What changes |
|---|---|---|
| How quickly do tokens appear when weights are resident? | [Alternating prompts](#how-much-work-belongs-on-the-gpu) | Two prompts of 34 tokens, 32 outputs each, prefix reuse disabled |
| Does the improvement survive a new coding request? | [Held-out code](#what-happens-when-weights-are-missing) | Another prompt of 55 tokens and 128 outputs, repeated three times |
| Does it help a session with overlapping requests? | [AgentX](#two-requests-on-one-slot) | AIPerf 0.15.0, one warm-up, two measured requests, reused prefix and queueing |
| Can the current graph meet 70 tokens/s? | [Verification time](#where-the-time-goes) | Thirteen decode steps from the same Y reply |

The working set includes the file-backed expert weights, the packed CPU matrices, GPU-resident projections, a draft network and the KV cache. The six GGUF files occupy 298.01 GB on disk. Device memory is 48 GiB and host cgroup memory is limited to 100 GiB. We used the same 14-thread host pool on physical cores in the mask 32–63. A separate idle service remained resident during the comparisons. The [final service checks](tensor-release.md) have their own conditions. The configured context is 1,048,576 tokens. All workloads on this page used short prompts.

## How much work belongs on the GPU?

In [one process](../measurements/tensor/tune.jsonl), after six settling requests, we ran seven placements over an X/Y pair, then reversed the order. Each line pools four requests and 124 arrival gaps. The changing control was read between requests by a diagnostic build. All 34 responses matched the pre-existing output digests. The process read counter stayed flat. These are small samples, especially when two settings are close.

| GPU assignment target | Reuse unpacked CPU weights across positions | Median ITL | P95 gap | Median tokens/s |
|---|---|---:|---:|---:|
| 56% | Off | 67.18 ms | 155.38 ms | 14.93 |
| 56% | On | 63.69 ms | 149.00 ms | 15.75 |
| 67% | Off | 63.87 ms | 147.81 ms | 15.69 |
| **67%** | **On** | **61.89 ms** | **142.48 ms** | **16.21** |
| 78% | Off | 62.09 ms | 142.79 ms | 16.17 |
| 78% | On | 61.93 ms | 143.90 ms | 16.18 |
| 100% | Off | 64.93 ms | 156.42 ms | 15.46 |

The target applies to position/expert assignments per projection. It is rounded to a whole number and the scheduler keeps a repeated expert on one side. A missing host copy can move an already resident group to the GPU beyond the target. Even the 100% setting needs the CPU whenever the device lacks weights.

**The lead over 78% is too small to establish an optimum.** On the independent ten-request runs with the same two prompts, the last four measured 15.60 tokens/s with the original CPU dots and 14.98 with grouping. The in-process sweep controls for more of the cache history. We kept 67% with grouping and explicitly checked the longer request. Raising the draft cap to three on the ungrouped version lowered warm throughput from 15.60 to 13.74 tokens/s. The engine accepted just one extra draft token per answer.

### How speed is computed

The client sees N non-empty streaming deltas and checks N against server usage. For these probes each run must produce 32 or 128 deltas as appropriate. The request ITL is (last delta time − first delta time) / (N − 1). Decode speed uses its reciprocal. We take separate medians of the request ITLs and speeds. P95 uses nearest rank over all the gaps in the stated window. These are host-side arrival times. Several arrivals can cluster after one verification pass. TTFT, prompt work and time between requests are excluded from decode speed. No cached response text is substituted for model output.

## What happens when weights are missing?

We asked for a Python implementation of interval merging with edge cases and tests. Each row starts a separate model process and sends [the same request](../scripts/extended.py) three times with temperature zero, seed 42 and no prefix reuse. Every cell describes a whole 128-token answer. Disk values are incremental Linux process read counters between the first output event and response completion, in decimal GB. Bytes read before the first token are recorded separately. Host page cache was left intact.

| Configuration | Run 1 ITL | Run 2 ITL | Run 3 ITL | Decode reads, runs 1 / 2 / 3 | Exact replies |
|---|---:|---:|---:|---|---:|
| [Earlier hybrid](../measurements/tensor/longbase.jsonl) | 514.61 ms | 388.69 ms | 395.55 ms | 52.31 / 37.25 / 38.41 GB | 3/3 |
| [Compatible dense reductions, initial placement](../measurements/tensor/longcompat.jsonl) | 482.84 ms | 384.79 ms | 420.54 ms | 49.11 / 35.95 / 41.20 GB | 3/3 |
| [Expert page hints, 67%](../measurements/tensor/pagerext.jsonl) | 278.19 ms | 137.53 ms | 66.17 ms | 37.36 / 9.49 / 0 GB | 3/3 |
| [Also use resident GPU copies](../measurements/tensor/longexclusive.jsonl) | 286.68 ms | 99.18 ms | 61.76 ms | 42.27 / 4.55 / 0 GB | 3/3 |
| [Also group CPU dots](../measurements/tensor/longmany.jsonl) | 272.38 ms | 91.21 ms | 63.57 ms | 37.65 / 3.16 / 0 GB | 3/3 |

The last row measured **3.67, 10.96 and 15.73 tokens/s**. The median hides a slow first run and an entirely resident third decode. Its pooled P95 gap was 759.23 ms. The main gain on this workload came with the drop in storage reads. The rows differ in memory history and sometimes in placement, so they cannot isolate the causal effect of each switch.

In the grouped run each repetition visited 7,097 distinct layer/expert pairs, with 3,776 in prompt processing, 5,747 during decode and 2,426 in both. All three route sequences matched. Each expert has three matrices of 3,870,720 bytes. Their distinct logical footprint was **76.75 GiB**, before any other model data or duplicate copies. This count uses IDs. Actual storage reads come from the process counter.

## Two requests on one slot

AIPerf 0.15.0 used the [pinned greedy replay](agentx-matched.md) with a 462→1 warm-up, then 399→25 and 399→24. The second request reused 395 prompt tokens on the server and waited for the first. Both server and client exited successfully. No request failed. We compared all three payloads, usage values and text digests before counting a gain.

| Measurement | Hybrid-wide | [Compatible projections](../measurements/tensor/agentx-compat.json) | [Also group and page experts](../measurements/tensor/agentx-aligned.json) |
|---|---:|---:|---:|
| First measured ITL | 801.27 ms | 729.14 ms | 444.96 ms |
| Second measured ITL | 136.02 ms | 126.63 ms | 85.92 ms |
| Mean ITL | 468.65 ms | 427.89 ms | 265.44 ms |
| Mean TTFT | 96.31 s | 95.29 s | 36.18 s |
| Measured duration | 109.62 s | 107.40 s | 43.68 s |
| Wall-clock output throughput | 0.447 tok/s | 0.456 tok/s | 1.122 tok/s |

AIPerf computes overall output throughput using 49 generated tokens divided by its observation window. In these exports, end time minus start time is a few milliseconds longer than the reported request span. The validator checks both timing fields. Wall-clock throughput includes waiting for the first token. It answers a different question from the warm decode rate. This diagnostic uses local overrides and excerpts, so it cannot be submitted as a full AgentX result.

### Two tempting speedups failed the output check

1. Applying the CPU accumulation order to all dense rows passed both short prompts and reached 16.68 tokens/s on the warm subset. It also recorded 383.78 ms mean ITL in AIPerf. It changed both measured [AgentX answers](../measurements/tensor/agentx-cpu-order.json) and all three [longer coding answers](../measurements/tensor/longtc.jsonl). The default keeps the original split between two reduction orders.
2. Using the ordinary prompt placement rule on the wide benchmark gave [302.07 ms](../measurements/tensor/agentx-many.json) but changed both measured text digests. Restoring the previous wide placement kept the hashes fixed. For an A/B comparison, use the same prefill policy on both sides.

Passing finite exact-output checks provides evidence for those inputs. It cannot establish general answer quality, equivalence under sampling or parity at the full context length.

## Earlier kernel experiments

Each row below uses the last four requests from a ten-request run, with the same two prompts alternating five times. At these positions the server read counter did not increase during the requests, and the output digests matched the stored references. Prompt caching was disabled. Each request used 34 input and 32 generated tokens. The first column gives the median of four per-request mean intervals, the second pools 124 event gaps using nearest rank, and the third takes the median of the four reciprocal rates.

| Measured configuration | Median ITL | P95 gap | Median tok/s |
|---|---:|---:|---:|
| Previous hybrid implementation, instrumented | 86.59 ms | 200.51 ms | 11.57 |
| Matrix instructions and joined expert gate/up projections | 71.08 ms | 164.67 ms | 14.13 |
| Also chain the two attention output projections | 68.53 ms | 162.58 ms | 14.63 |
| Same chain, graph counters disabled | 68.41 ms | 156.91 ms | 14.65 |
| Start the shared projections while routing | 64.88 ms | 148.48 ms | 15.47 |
| Change the expert tile from 32 rows to 16 | 62.31 ms | 143.11 ms | 16.10 |
| Optimize host and device compilation, counters off | 61.20 ms | 140.72 ms | 16.38 |
| Separate trial with all three routed projections on device | 63.35 ms | 150.95 ms | 15.80 |
| Experimental CPU-order rebuild, excluded for drift | 60.17 ms | 139.29 ms | 16.68 |

These are engineering iterations. The transition from the old path to the first matrix build changed several things together, including the device work share. The small differences between adjacent rows should not be interpreted as independent causal estimates. The full-expert trial was a separate branch and is excluded from the release.

**Including the first six requests changes the result.** Across all ten requests the experimental CPU-order build recorded 67.60 ms median ITL, a 235.27 ms P95 gap, 14.81 median tok/s and 4.93 GB of process storage reads. The previous instrumented build recorded 106.59 ms, a 1,035.90 ms P95, 9.55 tok/s and 58.36 GB of reads. The host page cache was not cleared. A separate idle fallback service was resident for the ten-request series. A fresh eight-request check of the previous live service with no storage reads gave 12.16 tok/s. These runs describe different states of memory residency.

## Where the time goes

We retained the last Y reply from each profiled run. It always had 13 verification steps, 26 proposed candidates, 18 accepted candidates and zero process reads. The remaining 13 tokens after the first arrived from the target itself. This accounts for all 31 output intervals. The table compares two instrumented builds. See [the single-service tests](tensor-release.md) for the installed profile with the added engram split.

| Mean time per verification step | Previous hybrid | Early 16-row branch | Clean compatible release |
|---|---:|---:|---:|
| Routed experts | 60.07 ms | 37.13 ms | **34.50 ms** |
| Large Q and output projections, shared projections and router | 54.73 ms | 37.46 ms | **41.91 ms** |
| Flash attention | 10.92 ms | 10.08 ms | 8.17 ms |
| Other recorded target work | 34.81 ms | 30.55 ms | 31.86 ms |
| **Recorded target total** | **160.51 ms** | **115.21 ms** | **116.45 ms** |
| Draft and auxiliary graphs | 18.63 ms | 17.18 ms | 17.22 ms |
| **Elapsed including unrecorded work** | **186.23 ms** | **139.24 ms** | **140.12 ms** |

The early branch used the CPU order for the Q8 projection rows and drifted on other prompts. It remains in the table to show the cost of preserving the earlier per-row arithmetic.

The worker-zero trace brackets graph operations and their final CPU barrier. It includes GPU time that this worker actually waits for. We retained all matrix calls and other operations lasting at least 4 microseconds. The recorded target total omits smaller operations, scheduler work between graphs and client overhead. Fused calls are charged to the first operation. The shared projections launch during routing, so we include the router with the dense group to avoid implying that early work disappeared. The counters measure elapsed host time at synchronization boundaries.

For the routed operations, the mean interval spent completing GPU work and copying its results was **15.67 ms** per step on the old build, 2.48 ms on the early branch and **5.44 ms** on the compatible release. This interval is already part of the routed total. Across 2,160 possible position/expert/projection assignments per step, the measured device share was 53.03%, 63.56% and 65.61% respectively. The last two runs targeted 67%. Repeated occurrences of the same expert within one projection are kept on the same device.

A 70 tok/s single stream would require 14.29 ms per output interval. With at most three new tokens per step the entire step has to fit into 42.86 ms even if both candidates always pass. In the recorded Y reply the actual 31/13 new tokens per step would require 34.07 ms. The two measured groups together took 76.41 ms in the compatible release. Even removing them and holding all other elapsed time fixed leaves 63.71 ms. This arithmetic applies only to this workload, verification width and execution schedule. It does not establish a hardware limit.

## How the new path works

- **Expert rows.** Each block retains its original 84 bytes for 256 weights. At admission, a device-side transform groups 16 output rows into the operands of an INT8 MUSA matrix multiply. A two-bit value times its four-bit scale is at most 45, so four bytes can be scaled in one packed integer without a carry between bytes. The activation fragments select the original eight partial sums and retain the GGML reduction order. The minimum correction is still applied separately. The kernel uses 64-bit offsets to reach high cache slots.
- **Paired gate and up.** The graph matcher requires adjacent raw projections, shared activations and IDs, compatible types and strides, and matching layer names. On a fully resident selection it quantizes the activations once and dispatches both sets of rows together. The CPU computes the remaining rows on both projections before it waits for the GPU. Cold groups follow the original admission path.
- **Attention projections.** Two 16-wide INT8 matrix products build each 32-value integer dot. FP32 accumulation follows the reference on each row. For eligible output A and B pairs, the first result stays on device. A kernel reorders the eight channel groups and quantizes in 32-value blocks before projection B. The consumer of B receives the final result. Narrow batches use 16-row tiles and the large vocabulary head uses 32 rows.
- **Shared experts.** The normalized input is already available to the router. The shared gate and up projections start on a separate stream at this point. The result waits in private storage until the graph reaches those outputs. The shared down projection continues through the host implementation. The graph drains outstanding work on an early exit.
- **Host memory.** With `LEAN_PACK=1`, the loader omits redundant packed host copies for the linked output matrices and the two early shared projections. The original weights remain mapped for fallback. The operating system can use the freed space for file-backed weights.

### Grouping, admission and host paging

- **Repeated CPU groups.** In the 51 decode steps of the coding reply, 19,941 single-position groups, 4,902 pairs and 2,245 triples account for all 36,480 selected positions. Of these positions, 45.34% belong to repeated groups. On the CPU the [AVX-512 VNNI kernel](../tensor/s4-many.h) unpacks the same two-bit block once for two to six activation vectors. Each vector keeps its own eight FP32 accumulators. The products of the two 128-value halves combine as integers first. The reduction and FMA order are preserved. A single position uses GGML's original kernel. The [isolated CPU checks](../measurements/tensor/checkmany.txt) use the exact GGML dot function as the oracle.
- **Resident copies.** The GPU has 3,450 slots, each holding all three projections for one layer/expert pair once loaded. A repeated visit admits a weight. If a selected group has a resident device copy but the host mapping has missing pages, the device can serve it even above the requested share. This exception is confined to short steps. A failed residency check leaves the proportional assignment in place.
- **File access.** The [paging patch](../tensor/paging.patch) inspects the complete selected range. The first page alone can be present due to an adjacent weight. It uses per-mapping random access hints, then asks Linux for the remainder from the first missing page on CPU-selected groups. No system read-ahead setting changes. These are advisory calls. Their effect depends on the backing filesystem and page cache.
- **Prefill.** The ordinary profile reuses resident GPU weights for short groups but keeps groups of at least eight positions eligible for the reference CPU tiled path. The AgentX profile keeps the earlier wide placement and seeds up to 56 frequent experts per layer for prefill batches of at least 128 positions. This distinction mattered to greedy text stability in the matched replay.
- **Reduction order.** On Q8 matrices, original GPU rows keep their previous reduction tree. Other rows accumulate in the CPU's block order, even when they now execute on the device. The split points are specific to the earlier 35% Q, 32% A and 38% B settings with tile rounding. The new Q dispatch target is 60%. The linked A/B path owns both complete matrices.

## Numerical checks and rejected paths

The [clean-build check log](../measurements/tensor/kernel-checks.txt) contains 36 dense shape/batch checks, 22 direct expert comparisons with the CPU implementation and six end-to-end A/B projection checks. The expert and chained checks had zero unequal outputs on those inputs. The head test uses a relative L2 tolerance against an independent scalar calculation. The real-weight shadow mode also compared routed outputs and selected dense rows. The [release test output](../measurements/tensor/release-numeric.txt) also includes 10 grouped host checks and 25 comparisons against the previous dense split.

At 11 expert assignments, the isolated 5,120-input projection went from 404.07 to 148.81 microseconds and the 2,304-input projection went from 336.95 to 141.60 microseconds. See [the kernel table](../measurements/tensor/q2-comparison.csv). These best repeated, device-only measurements exclude transfers and cold admissions. The q2 check script repeats the numerical comparison with a different placement pattern and reports medians.

One split-depth reduction was faster in isolation but changed a generated answer. The released path preserves the earlier per-row reduction order. A separate large cooperative polling test stalled and was terminated. It is not part of the build. Another branch performed the clamped activation and re-quantization on the device. Its first version failed an exact shadow check. A revised range reduction matched the tested quantized results, but the full chain did not improve the warm median. The clamped activation and down-projection boundary remain explicit in the selected implementation.

## Reproduction

Use a separate pinned source checkout. The tensor extension has a dedicated ABI. It targets x86-64 Linux with AVX-512 VNNI, MUSA 5.2 and an mp_22 device. Keep a working copy of the earlier service. Use an empty build directory and allow sufficient free device memory. The large-slot check includes an allocation of about 4.35 GB. The build uses the [same model and draft](reproduce.md#2-weights).

```bash
git clone https://github.com/ggml-org/llama.cpp.git vendor/llama-tensor
git -C vendor/llama-tensor checkout --detach 1f073164f92910765f9d4bbb1813af7b911f0d12
bash tensor/build.sh vendor/llama-tensor
S4_LARGE_TEST=1 bash tensor/check.sh
```

The last command includes the legacy GPU comparison if the older bridge library is present. Run `bash bridge/build.sh` first if needed. All source and model variables must be set from the repository root. Adapt CPU_LIST to your socket and physical cores.

```bash
export MODEL="$WEIGHTS/DeepSeek-V4.1-Flash-1214-Q2_K_S-00001-of-00006.gguf"
export DRAFT="$WEIGHTS/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf"
export CPU_LIST=32-63 THREADS=14 PORT=18082 LEAN_PACK=1
bash tensor/serve.sh tensor >tensor-server.log 2>&1 &
pid=$!
# Run the probes once the local health endpoint reports ok.
until curl -fsS http://127.0.0.1:18082/health; do
    kill -0 "$pid" || exit 1
    sleep 2
done
python3 scripts/bench.py --server-pid "$pid" --port 18082 --rounds 5 --out results/short.jsonl
python3 scripts/heldout.py --port 18082 --out results/heldout.jsonl
kill -TERM "$pid"
wait "$pid"
```

Start another fresh server for the coding probe and record the new PID. Use a new output filename each time. Reusing the server across different workloads changes weight residency.

```bash
bash tensor/serve.sh tensor >tensor-coding.log 2>&1 &
pid=$!
until curl -fsS http://127.0.0.1:18082/health; do
    kill -0 "$pid" || exit 1
    sleep 2
done
python3 scripts/extended.py --server-pid "$pid" --port 18082 --rounds 3 --out results/intervals.jsonl
kill -TERM "$pid"
wait "$pid"
```

| Profile | Purpose |
|---|---|
| `tensor` | Ordinary two-token run with grouped CPU dots, page hints and memory-aware routing |
| `tensor-engram` | The installed variant with 80% of both engram projections on the GPU |
| `tensor-wide-engram` | The same optional split in a separate wide-prefill test |
| `tensor-wide` | Wide prefill for the matched AgentX replay, 54% assignment target and the original seeding rule |
| `compat` and `compat-wide` | Compatible matrix reductions with earlier page handling for comparison |
| `cpu-order` | Experimental reduction variant known to change longer answers |
| `verify` | Diagnostic double computation for selected kernels, comparing with the CPU arithmetic path |

For the AgentX comparison follow the [local replay instructions](agentx-matched.md) and reuse the same reference ID. Run the earlier hybrid-wide service and the new tensor-wide service one at a time. Use `GREEDY=1` and `CAPTURE=1` on both. Keep raw requests and headers local.

### Audit without a GPU

```bash
python3 analysis/tensor_results.py
python3 analysis/tensor_trace.py
python3 analysis/tensor_validation.py
python3 analysis/recheck.py measurements/tensor/previous.jsonl measurements/tensor/many.jsonl
python3 -m unittest discover -s analysis
python3 -m unittest discover -s scripts
```

The old clean-build receipt is a diagnostic for the CPU-order branch. The independently built compatible release uses different filenames. The validation script requires strict matching for the retained AIPerf comparisons and labels the negative controls separately.

### Timing instrumentation

Use [the optional patch](../tensor/instrument.patch) on a separate copy of the tensor build to capture the retained graph records. Apply it to the already patched llama.cpp source, rebuild the server, and point `S4_TENSOR_TRACE` to a fresh private file. Timers are off in the normal release. The [normalized traces](../measurements/tensor/operator-traces/) preserve operation identities and durations from the diagnostic builds. Each graph starts with `G node_count`. A row contains the graph node index, operation, weight label, dispatched GPU assignment count, elapsed microseconds, final barrier microseconds and finish microseconds. The last field measures the final synchronization and result-copy interval. The [step table](../measurements/tensor/steps.csv) and [routed-operation table](../measurements/tensor/router.csv) contain the per-step aggregates.

The original hierarchy and hardware limits still apply. No weight shard, machine credential or private prompt is required to audit the archived data.
