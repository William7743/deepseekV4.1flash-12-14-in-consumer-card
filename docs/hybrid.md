# Sharing live decode work between the host and the S4000

The starting point was a fast CPU path for routed experts and a MUSA output projection. After instrumenting the actual target-model routes, we tried running the CPU and GPU on **different parts of the same projection**. Both devices use the selected model weights. Nothing here saves generated answers or skips target verification.

### Server lifetime

Revision bb3fb17 could crash after serving all requests. A one-question reproduction exited with status 139. Its stack reached `musaStreamDestroy` from the dense scratch destructor during process exit. The model now releases the additional streams, pinned buffers and GPU weights before backend teardown. Both reset paths tolerate an already released stream. Rebuild with `bash hybrid/build.sh vendor/llama.cpp` to apply the lifetime patch and rebuild the extension.

With the same S4000, three isolated post-fix processes passed answer and exit checks, using a 48-slot diagnostic expert cache, the same cache without an injected diagnostic hook and the 3,450-slot wide profile. The standalone [shutdown check](../hybrid/check-shutdown.sh) also returned zero using 3,450 slots. It starts a private process on port 18082 by default, verifies two answers, sends SIGTERM, then requires a clean process exit and the resource-release message. Run it with `bash hybrid/check-shutdown.sh hybrid` after exporting MODEL and DRAFT. An error-free client run alone cannot verify process teardown.

## What a new build delivered

One process served four consecutive X/Y pairs on loopback. The two public prompts use 34 input tokens, 32 output tokens and 31 measured text gaps. Prompt reuse was off. The target, draft, context window and draft cap stayed fixed. The last four results describe repeat performance. The complete sequence includes setup, warm-up and storage activity.

| Build and selection | Requests | Median request ITL | P95 of all gaps | Median decode rate |
|---|---:|---:|---:|---:|
| Output head only, original run, last four | 4 | 105.92 ms | 246.55 ms | 9.46 tok/s |
| Hybrid prototype, last four | 4 | 83.96 ms | 207.10 ms | 11.92 tok/s |
| Rebuilt hybrid, last four | 4 | 81.65 ms | 209.02 ms | 12.32 tok/s |
| Output head only, original run, all | 8 | 116.98 ms | 847.24 ms | 8.56 tok/s |
| Hybrid prototype, all | 8 | 95.54 ms | 1,212.06 ms | 10.49 tok/s |
| Rebuilt hybrid, all | 8 | 129.83 ms | 1,205.30 ms | 8.12 tok/s |

The rebuilt hybrid reduced the median interval in the final four requests by **22.9%** relative to the earlier head-only run. Across all eight it was slower and had longer tail stalls. The trials ran at different times. A separate idle service remained resident during the newer tests, and the operating system's file cache was uncontrolled. Therefore this is evidence of repeatable fast intervals on these two prompts, with no causal estimate of the improvement on unseen traffic.

The two hybrid runs reproduced all answer hashes. One unrelated 50% split and one earlier repacked combination changed a line break on Y. The timing archive keeps those attempts as `reject-50` and `reject-repacked`. They are excluded from the matched table. Two prompts and a deterministic sampler cannot establish general answer quality.

## What happens during one target step

1. **Split three dense Q8 operations by rows.** One CPU worker dispatches the first group of rows to MUSA. The remaining workers run AVX-512 VNNI on the rest. The query B and output A/B percentages are 35, 32 and 38, rounded to groups of 16 rows. These are empirical settings for this machine. The GPU head remains fully resident.
2. **Use the router's actual decisions.** Each of 40 target layers selects six of 384 experts per position. The three matrices belonging to a layer and expert use 11,612,160 bytes in the original Q2_K layout. The default 3,450 slots reserve about 37.31 GiB, before other weights and work buffers. The client neither preloads prompt-specific plans nor passes any target text to the scheduler.
3. **Handle a miss on the CPU.** By default, a second selection in a separate small forward admits the expert while capacity remains. CPU workers divide the copying of each newly admitted matrix into cache-line-aligned slices of pinned memory. Two staging buffers and device events allow later transfers to proceed without waiting on every copy. A newly admitted projection still runs on the CPU for the current call. The next device launch uses the same stream, after the copy.
4. **Group repeated expert IDs.** During verification, different positions can route to the same expert. Keep that expert's uses together to avoid reading its weights on both devices in one operation. When the device budget is tight, prefer groups with fewer positions. The [GPU cap comparison](assignment.md) led to a cap of 54% of the selected position/expert pairs, rounded to the nearest whole pair. The observed dispatch fraction depends on actual residency.
5. **Merge at the original output offsets.** The CPU calculates the remaining projections during GPU execution. The host synchronizes the device before the next dependent operation. A vectorized four-stream hyper-connection update reduces the overhead of the residual path for small batches.

The optional `hybrid-wide` configuration also allows routing in batches of up to 512 positions. For the first prefill of at least 128 positions in a layer it admits up to 56 experts selected at least twice, in decreasing frequency. The admission decisions use only the current or previous steps. This experiment has no eviction policy. Early traffic can occupy every slot. Restart between unrelated trials or when changing the model.

## Reproduce

Follow the [base build and weight setup](reproduce.md) first. Make sure the previous server has stopped before rebuilding its libraries. Keep the same source and build directories.

```bash
bash hybrid/build.sh vendor/llama.cpp
bash hybrid/check.sh
bash scripts/serve.sh hybrid
```

In another terminal, run the client from the repository root.

```bash
python3 scripts/bench.py --rounds 4 --out results/hybrid.jsonl
python3 analysis/hybrid.py
```

The first command measures the running service. The second recomputes the [archived results](../measurements/hybrid.jsonl). Compare them with [the original series](../analysis/data.jsonl). A per-request rate is the reciprocal of that request's mean ITL. The median of rates can differ from the reciprocal of the median interval. P95 pools the actual gaps using nearest rank. The single-prompt trials report the last three requests and the alternating trials report the last four, consistently across profiles.

For the [AgentX comparison](agentx.md), use `bash scripts/serve.sh hybrid-wide` after stopping the previous process. To return to the head-only path, restart with `bash scripts/serve.sh bridge`. The four base patches remain independently usable.

### Verification and limits

- [The MUSA check](../hybrid/check.mu) compares 12 matrix/selection shapes with the pinned GGML CPU dot product. The [captured run](../measurements/q2-musa.txt) had zero unequal floats in all 12 cases. The eight-lane GPU reduction follows the CPU's order of partial sums. This depends on compiler and hardware. Synthetic GB/s divides the source matrix size by isolated kernel time.
- Real-weight shadow tests compared CPU and GPU vectors before advancing to live dispatch. One check logged 32,358 vectors with zero relative difference. Tiled prefill can change rounding. The wide check logged 42,036 comparisons with maximum relative L2 error below 5 × 10⁻⁷. For diagnostics set `S4_SPLIT_SHADOW=1` to compute both paths, `S4_CHECK_TILED=1` to allow relative error up to 0.0002 when testing tiled prefill, and `S4_ROWS_VERIFY=1` to compare the dense rows. Shadow timings are unsuitable for performance reporting.
- Device offsets use 64-bit arithmetic. An earlier 32-bit address calculation failed on large slot indices even though small shapes passed. Hardware smoke tests should include late cache slots.
- Use one Linux x86-64 process, one device, one slot and one immutable model for the process lifetime. This code was tested on MUSA 5.2, architecture mp_22. It relies on internal GGML shapes, buffers and work allocation. Start with smaller `S4_SPLIT_SLOTS` if VRAM is shared. A failed reservation can disable the expert cache. Check the initialization message and actual GPU use.
- Optional `S4_ROUTE_LOG` records selected expert IDs. Treat local routing logs as potentially sensitive. The [public example](routes.md) uses only the included synthetic questions.

## Related work

[Fiddler](https://arxiv.org/abs/2402.07033) explores CPU and GPU coordination for mixture-of-experts inference. [HeteroMoE](https://arxiv.org/abs/2611.40668) uses activation patterns and cache state to partition expert work. The implementation here combines a Q2_K MUSA reduction matching the tested CPU order, whole-expert assignment during draft verification, a two-buffer upload path and split dense rows. The percentages were chosen experimentally. We make no claim of priority.
