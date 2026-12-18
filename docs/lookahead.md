# What makes a single user wait after 132K tokens?

**All six new coding questions finished sooner. Median time to first text fell 27.3%, from 5.87 s to 4.27 s. Decode speed rose 3.3%, from 20.49 to 21.17 tokens/s.** The largest improvement came when a simulated tool added 1,536 tokens to an existing long context. Median time to first text fell from 61.59 s to 29.71 s.

The target was at least **31 tokens/s on the first coding reply** following a long conversation. No coding question reached that speed. The fastest reached 22.79. The first question of each fresh process deserves separate attention. Those two rates changed from 22.79 to 19.67 and from 20.07 to 22.79 tokens/s. Both complete replies arrived sooner. One streamed more slowly.

[Build and reproduce](../experiments/lookahead/README.md) · [Request measurements](../measurements/lookahead/README.md) · [Recompute the comparison](../analysis/lookahead_report.py) · [Check the kernels](../analysis/lookahead_micro.py)

![Time to first text and decode speed for all six coding tasks](lookahead.png)

## Compare like with like

The control was the [balanced build](first-use.md). The earlier 16.89 tokens/s came from a different set of twelve problems. We reran the control on the same six new questions used for this comparison. Each answer generated 128 tokens. None reused a prompt token. Both arms used the same weights, DSpark draft and proposal limits, with temperature zero and seed 42.

| Observable at the client | Previous | Candidate | Faster cases |
|---|---:|---:|---:|
| Time to first nonempty text | 5.87 s | 4.27 s | 6 / 6 |
| Mean gap within a reply, median across replies | 48.82 ms | 47.24 ms | 5 / 6 |
| Output tokens per second during generation | 20.49 | 21.17 | 5 / 6 |
| P95 gap over all 762 intervals | 221.87 ms | 213.77 ms | 5 / 6 by per-reply P95 |
| Complete HTTP response | 12.95 s | 10.76 s | 6 / 6 |
| Sum of the six HTTP response times | 77.73 s | 65.81 s | — |

For a request with N generated tokens we measured (N − 1) divided by the time from the first to last nonempty text event. All measured streams had one text event per generated token. The inverse of the rate is that request's mean output interval. We take medians independently and pool adjacent gaps for nearest-rank P95. Speculative verification produces bursts. A 47 ms mean interval still allows pauses over 200 ms. Full response time includes finalization and reading the complete HTTP body. The explicit preceding slot restore is timed separately.

**Where the first reply regressed.** On the LRU task, P95 increased from 214.25 to 266.95 ms. The previous build found 442,911 host pages missing when preparing its plan, and the candidate found 2,349,267. Those counters cover different plans. The OS page cache was shared between processes. The counters show unequal memory conditions. They cannot establish the cause of the slowdown. In the reversed group the two first requests found about 1.1 million missing pages each. See [A control](../measurements/lookahead/a27base/events.txt), [A candidate](../measurements/lookahead/a27trial/events.txt), [B candidate](../measurements/lookahead/b27trial/events.txt) and [B control](../measurements/lookahead/b27base/events.txt).

## Return to the same long conversation

Every coding request was immediately followed by a restore of the same 132,270-token snapshot and two serial [AgentX-derived requests](agent-ttot.md). Each contained 132,227 prompt tokens and generated 63 or 44 tokens. The first request had either 68 or four new positions, depending on the exact prefix retained. The second had four. All twelve completed sooner. Eleven decoded faster.

| Request | Reused | Pairs | First text, s | Decode, tokens/s | Full response, s |
|---|---:|---:|---:|---:|---:|
| First | 132,159 | 2 | 3.44 → 2.65 | 13.10 → 13.43 | 8.19 → 7.28 |
| First | 132,223 | 4 | 1.11 → 1.05 | 13.10 → 13.42 | 5.85 → 5.69 |
| Second | 132,223 | 6 | 1.31 → 1.31 | 12.64 → 12.94 | 4.71 → 4.64 |

The median elapsed time to restore the snapshot and finish **both** requests fell from 11.31 to 10.96 seconds. Across all 12 individual long responses, median first-text latency was 1.304 vs 1.309 seconds. Median decode was 12.83 vs 13.25 tokens/s and pooled P95 was 169.29 vs 164.28 ms. These subgroups contain repeated continuations of one fixture. The 1,048,576-token setting is the configured limit. No million-token prefill was run.

Cold initialization remains variable. The first learning pair in group A took 23.42 vs 29.60 seconds of HTTP time. In group B it took 28.42 vs 22.02. Cold server startup and all learning requests are excluded from the subsequent coding and long-return medians.

## Tool returns with the same cached history

The [input generator](../scripts/append_inputs.py) uses AIPerf 0.15.0 to rebuild synthetic token blocks from a pinned [public WEKA-format corpus](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/tree/23f152f6f0f9399a85901b89a6458def0ef16729). We joined a controlled suffix to the anchor and checked the actual token counts at the server. All four pairs reused 132,159 positions and generated exactly 48 tokens. The two suffix lengths were reserved for the final comparison. The original sessions did not contain these combined requests.

| New input | Input in total | Pairs | First text, s | Mean interval, ms | Pooled P95 gap, ms | Full response, s |
|---|---:|---:|---:|---:|---:|---:|
| 256 | 132,415 | 2 | 19.08 → 10.30 | 106.81 → 77.49 | 304.44 → 168.68 | 24.10 → 14.32 |
| 1,536 | 133,695 | 2 | 61.59 → 29.71 | 125.64 → 79.12 | 322.81 → 168.98 | 67.50 → 33.81 |

At 1,536 new tokens, server process reads after first text fell from 3.99 to 0.65 decimal GB per reply, including finalization. Total HTTP time fell in both orders. In group A it moved from 66.15 to 34.79 seconds. In group B it moved from 68.85 to 32.82. These are serial HTTP sensitivity tests. They do not constitute a full 393-session AgentX submission.

## What changed in the engine

1. **Keep useful expert weights where they already are.** The earlier planner considered a frequently selected expert a potential CPU-only tiled operation. The [grouped prefill implementation](../experiments/agent/prefill) can run the same tiled reduction on a resident GPU expert when the host confirms eligibility. The new [placement code](../experiments/lookahead/device.patch) carries that capability into planning. The first handoff went from 219 moved expert triplets to zero in all four locked processes. Unsupported work still uses the original weight mapping. The expert budget stayed at 3,450 triplets.
2. **Overlap only the safe host work.** Complete uploads first, then release unused host duplicates and prepare the CPU's immutable working set while computing the first short prompt. Join before changing the plan, releasing the matrices or finalizing the request. This leaves the cost visible if host work runs late. The diagnostic page census was disabled in timed candidates.
3. **Decide from the reused prefix.** After the server determines the cache hit, it reports total and reused tokens to the CPU. A prompt of at least 4,096 positions with at least 512 reused and at least 96 new positions can stream missing expert matrices through the existing aligned direct-read buffer. Four-token returns avoid that path. A short-lived page-presence hint can save repeated residency checks. Eviction weights repeated use, prompt demand and observed read cost. A stale hint can cause a normal page fault, with identical model data. The selected setting keeps 1,104 temporary frames and clears them at the request boundary.
4. **Process two draft blocks together on the CPU.** The [MXFP4 kernel](../experiments/lookahead/s25-draft.h) places even and odd blocks in separate halves of a 512-bit register. It applies the integer correction for a biased VNNI dot before the same floating-point reductions. An activation containing −128 falls back to the original calculation. A separate live diagnostic checked at least 16,777,216 FP32 results against the old dot product.
5. **Parallelize the integer part of a dense GPU projection.** Two warps compute eight consecutive Q8 block dots and their scale factors. The [MUSA kernel](../experiments/lookahead/s27-ordered.cuh) consumes those results in the original floating-point order. At five positions the two linked output projections took 513.04 vs 446.57 microseconds, using the median of two run medians. The narrow query tail did not improve consistently. We left it on the previous path.

The [component checks](../analysis/lookahead_micro.py) validated 148,480 draft outputs for the selected variant and 3,628,800 candidate FP32 comparisons on the dense tails. Repeated comparisons are included. The draft microbenchmark's 1.71–3.23× factors depend on the number of positions sharing a weight and use the best of four timings for each implementation. They should not be applied to full requests.

## Where the ideas came from

[Janus](https://arxiv.org/abs/2609.36938) drew our attention to append prefill. It predicts KV demand using intermediate model states. Our test streams selected **expert weights**. Main KV remains in host memory. [PDScope](https://arxiv.org/abs/2610.39216) and [adaptive expert assignment](https://arxiv.org/abs/2610.23006) motivated separate treatment of prompt and generation work. [SGLang's SSD Expert Pack](https://www.lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/) illustrates explicit staging of selected experts. This experiment kept the six original GGUF shards.

We also tested predictions suggested by [Fate](https://arxiv.org/abs/2502.12224) and [SP-MoE](https://arxiv.org/abs/2510.10302). Applying the next router to the previous layer's states covered 8,621 of 11,342 measured prompt reads and 4,623 of 9,151 decode reads in an [offline diagnostic](../measurements/lookahead/trace1/prediction.json). Coverage uses the union of predicted experts over positions of the same width. False positives and late reads still cost bandwidth. On the first development task, the [small prefetch trial](../measurements/lookahead/ahead1/events.txt) issued 2,533 reads, with 458 ready hits and four late hits. We excluded that path.

## What still limits 31 tokens/s

At 31 tokens/s, a 128-token reply has 4.097 seconds for the 127 intervals after first text. Our fastest question took 5.57 seconds for those intervals. Our slowest took 7.11. Reaching the target would require cutting a further 26.5% to 42.4% of measured generation time, depending on the question. Reducing only the initial wait cannot achieve that.

The [locked schedule](../measurements/lookahead/lock27.json) used four fresh server processes in control, candidate, candidate, control order. Each began with three pairs of long requests. A process saw each new coding problem once. We then checked 12 learning pairs, 18 alternating code/long pairs and four tool-return pairs. All 34 matched on request and response hashes, actual usage, cache reuse, stream counts and draft counters. The OS page cache was left intact. The results describe one machine and a small sample. Response equality does not check whether the generated code is correct.

## Deployment verification

The [live check](../measurements/lookahead/live27/checks.json) matched all six library digests to the lock. A clean rebuild of the MUSA projection library produced the same binary. Nine development streams matched. Restoring the original 132,270-token conversation and saving it again reproduced all 457,320,868 bytes. A [separate experiment](../measurements/lookahead/README.md#component-checks) prepared weights a turn earlier. Both preceding long turns became slower, so that change stayed out of the deployment.
