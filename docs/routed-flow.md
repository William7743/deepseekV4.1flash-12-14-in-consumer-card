# Faster first coding replies after a long conversation

**All four unseen coding replies decoded faster. None reached 31 tokens/s.** With the same four draft positions, median decode rose from 24.09 to 24.83 tokens/s and the pooled P95 gap fell from 189.49 to 179.42 ms. The previous build stays live. The eight long continuations lost 0.32% in median decode, enough to miss the rule we set before testing.

[Checked measurements](../measurements/routed-flow/README.md) · [Rebuild and run](../experiments/routed-flow/README.md) · [Compute the comparison](../analysis/routed_flow.py) · [中文结果](zh.md)

![Four matched comparisons. Python gained the most. All four finished below 31 tokens per second.](routed-flow.png)

## What the user experienced

Each question was the first coding request in a fresh process after three pairs of long continuations. Both arms used one MTT S4000, DeepSeek V4.1 Flash 1214 Q2_K_S, DSpark, a 2 GiB prompt cache, one slot, streaming and greedy generation. Each code prompt reused zero tokens and reached 128 output tokens. The builds, [questions digest and run order](../measurements/routed-flow/frozen45.json) were locked before the [four questions](../scripts/fresh_cycle_cases.py) reached the server. The control is the [previous release](switch-intervals.md), retested on this set. Its older 25.42 tokens/s came from different questions.

| First question | Input | First text, s | Decode, tok/s | Mean gap, ms | P95 gap, ms | Full HTTP time, s |
|---|---:|---:|---:|---:|---:|---:|
| Python, merge lists | 57 | 2.80 → 2.65 | 26.32 → **29.20** | 37.99 → 34.24 | 187.67 → 166.70 | 8.04 → 7.40 |
| Rust, count equal runs | 56 | 2.64 → 2.59 | 24.32 → **25.61** | 41.12 → 39.04 | 181.85 → 170.83 | 8.27 → 7.95 |
| Go, increasing segment | 86 | 3.27 → 3.23 | 22.44 → **23.82** | 44.55 → 41.97 | 184.58 → 170.27 | 9.34 → 8.97 |
| TypeScript, group scores | 107 | 3.81 → 4.28 | 23.86 → **24.05** | 41.92 → 41.58 | 203.99 → 199.14 | 9.54 → 9.88 |
| Median, P95 pooled | | **3.03 → 2.94** | **24.09 → 24.83** | **41.52 → 40.31** | **189.49 → 179.42** | **8.80 → 8.46** |

TypeScript shows why decode alone can mislead. The first text arrived 475 ms later. Faster generation recovered only part of that delay. The complete response took 337 ms longer. On the other three questions the candidate won on all five latency and rate measurements.

There was one nonempty text event per output token on this endpoint. For output length N, rate is (N − 1) divided by the seconds between first and last text. Mean interval is that elapsed time divided by N − 1. Each column uses its own median. The nearest-rank P95 uses all 508 gaps per build. Draft verification delivers tokens in bursts. Even the fastest new answer had a 167 ms P95 pause. Full HTTP time includes finalization.

## The cost of switching back

We restored the exact 132,270-token session, then replayed two 132,227-token inputs after every coding answer. The first reused 132,159 tokens and produced 63. The second reused 132,223 and produced 44. The separate return clock starts before restoring and stops after the second response body. The 24 warm-up requests per arm do not enter these measurements.

| Long-history check | Previous | Candidate |
|---|---:|---:|
| Median decode across eight replies | 14.251 tok/s | 14.205 tok/s |
| Pooled P95 gap | 157.70 ms | 161.88 ms |
| Median time through both responses | 11.607 s | 11.594 s |
| Slowest time through both responses | 12.278 s | 12.800 s |
| Add 256 tokens, first text / full HTTP | 8.94 / 12.81 s | 8.80 / 12.75 s |
| Add 1,536 tokens, first text / full HTTP | 29.03 / 33.10 s | 28.32 / 32.40 s |

Long decode improved on four responses and fell on four. Both arms slowed late in the fourth pair. The candidate also had slower long warm-up replies in that period. This small, shared-host experiment cannot isolate the cause. We required both long medians to hold or improve and applied no tolerance after the fact. The separate 256- and 1,536-token probes use [synthetic AIPerf 0.15.0 inputs](../scripts/append_inputs.py) joined to a cached AgentX-derived prefix. Each size has one pair. Both completed sooner, while their decode rates fell from 12.82 to 12.59 and 12.17 to 12.15 tok/s, respectively.

## Why the scheduling change helps

A diagnostic build recorded 4,360 layer visits with five verification positions. The side finishing last changed with disk traffic. With zero direct reads the median host path took 689 µs and the device path 1,464 µs. With more than three reads they took 2,159 and 1,138 µs. Static assignment leaves a different resource waiting in those two cases. The labels include host coordination and waiting. They do not measure isolated GPU kernel duration.

* **Run a ready expert through its down projection.** Once all gate and up chunks and the down matrix for that expert are ready, the last contributor computes its activation and queues its down rows. Other experts can still be waiting for storage. Idle workers help prepare the GPU-owned rows. A futex wakes waiting workers when those rows are readable. [Dependency tracking and graph guards](../experiments/routed-flow/s35-chain.h)
* **Reduce the six weighted results in their original order.** Private storage keeps the source data alive until workers finish reading. The reduction keeps separate FP32 multiply and add operations. The original graph handles other shapes. [Ordered reduction](../experiments/routed-flow/s47-sum.h)
* **Start the attention output projections earlier.** The leader submits the two dense projections, then the CPU runs the independent hyper-connection operations. It joins the stream before the first consumer. The source checks tensor uses, memory overlap and the intervening operators. [Host checks](../experiments/routed-flow/s47-ab.h) · [MUSA side](../experiments/routed-flow/device.patch)
* **Vectorize Q8_K packing.** AVX-512 keeps the sign of the first absolute maximum and rounds the scaled product separately. Across 65,536 synthetic blocks it reproduced the reference bytes. The isolated speedup was 5.43× on 2,304 values and 5.51× on 5,120. The integrated path uses the 2,304-value rows. Complete gains were much smaller. [Implementation](../experiments/routed-flow/s44-pack.h) · [Synthetic test](../experiments/routed-flow/check44.c)

The [verification log](../measurements/routed-flow/proof47a/events.txt) records comparisons through at least 152,371,200 routed FP32 values, 25,395,200 weighted sums and 24,576,000 dense projection values. The timed build omits that duplicate computation. The control and candidate matched on payload and text hashes, token and cache counts, event counts and draft counters across **38 pairs**. We did not execute the generated snippets. A 128-token prefix can end before a complete program or its tests.

## What 31 tokens/s requires

A reply with 128 output tokens has 127 intervals. To reach 31, generation after first text must fit in **4.097 seconds**. Each pass contributes a target token and the accepted proposals. In these runs the observed pass count is 127 minus accepted proposals. Its average time includes the entire client interval, including draft, target verification and delivery.

| Task | Accepted / proposed | Passes | Candidate ms/pass | Required ms/pass at that acceptance |
|---|---:|---:|---:|---:|
| Python | 100 / 105 | 27 | 161.07 | 151.73 |
| Rust | 97 / 118 | 30 | 165.27 | 136.56 |
| Go | 95 / 127 | 32 | 166.59 | 128.02 |
| TypeScript | 99 / 110 | 28 | 188.61 | 146.31 |

Four proposals permit at most five verified positions per pass. Even an ideal 26-pass reply needs a pass time at or below 157.57 ms. All four observed averages exceeded that. Reducing the cost of each pass still matters even with perfect acceptance.

An earlier [operation trace](../measurements/routed-flow/micro/operators43.csv) on a development question puts the mean time for the 4,993-node verification graph at 152.66 ms. Routed expert operations including I/O took 77.26 ms. Dense matmuls took 48.23 ms, including 19.31 ms for the paired attention output projections. The separate 416-node draft graph averaged 19.46 ms. Graph counts differ, so these are diagnostic means from an earlier build. The next useful target is the slowest cold expert in a layer, measured alongside the prompt-specific acceptance rate.

## When a fifth proposal helps

On an already familiar Rust development request the [five-position run](../measurements/routed-flow/five48a/exposure.jsonl) reached **31.335 tokens/s**, a 31.913 ms mean interval. It accepted 105 of 108 proposals and needed only 22 passes after first text. The control produced identical text. On a second development request from the same stream, Python reached 27.94. The more difficult third prompt produced a different text hash. That last result cannot support a matched speed claim.

The [fixed-ceiling diagnostic](../measurements/routed-flow/basecap48a/exposure.jsonl) kept the four-position CPU path and issued at most four proposals while configuring a maximum of five. It still changed the third answer. The ceiling also affects recurrent rollback capacity. The [rollback diagnostic](../measurements/routed-flow/rs49a/exposure.jsonl) kept four rollback positions, permitted adaptive drafts and relied on the server's checkpoint fallback for longer proposals. It recovered the original third answer, including the 82 accepted and 174 proposed tokens. The first reply ran at 30.05 tokens/s. This narrows the cause, without establishing that every mismatch is explained by rollback.

We locked a separate five-position arm in advance. Each process got the same three long pairs, one coding question and two return requests. The four trials ran after the primary comparison in reverse question order. Time effects can confound the width comparison.

| Question | Four proposals, tok/s | Five proposals, tok/s | Fifth-arm accepted / proposed | Fifth-arm P95 gap |
|---|---:|---:|---:|---:|
| Python | 29.20 | 26.77 | 103 / 115 | 200.76 ms |
| Rust | 25.61 | 23.47 | 99 / 139 | 197.62 ms |
| Go | 23.82 | 22.24 | 99 / 136 | 217.70 ms |
| TypeScript | 24.05 | 26.73 | 103 / 115 | 204.95 ms |

All four exploratory answers matched. Their long returns took 12.77–12.83 s, slower than the corresponding controls. The highest coding speed here was 26.77. Both the primary and exploratory sets had **zero of four** replies at 31 tokens/s. These observations rule out treating an additional draft position as a general solution. [Audit each comparison](../analysis/routed_wide.py)

## Which research ideas survived contact with this machine?

| Reading | Decision and local evidence |
|---|---|
| [Myla](https://arxiv.org/html/2612.13878v1) and [Apex](https://arxiv.org/html/2610.23006v1) address the critical path of heterogeneous expert execution. | We give each routed expert a readiness counter and keep the six-term output reduction in its original order. The dependency combines completion of the two sets of dot products with availability of the third weight matrix. |
| [Ferry](https://arxiv.org/html/2612.14885v1) separates transfer choices from routing decisions. [SSD-LLaMA](https://arxiv.org/html/2609.18110v1) groups expert weights for storage access. | Our existing direct reader still retrieves the exact requested weights. On the deployed file layout, dividing each projection read into two, three or four parts increased median elapsed time at all three tested group counts. We kept the existing reads. This experiment did not evaluate an offline repack. |
| [DraftExpert](https://arxiv.org/html/2607.24434v1) accounts for the additional expert work caused by more speculation. [DSpark](https://arxiv.org/abs/2607.05147) proposes a block of candidates. | We measured marginal cost using elapsed time and realized acceptance. Requiring good prior acceptance helped some requests. One answer still changed when only the configured ceiling grew while the realized proposal cap stayed at four. We isolated a rollback-state effect before deciding against using five proposals by default. |
| [TileKV](https://arxiv.org/html/2612.12029v1) motivates sharing KV reads across queries. | A local CPU panel sweep reproduced the reference outputs. Its best small-width change did not hold at the five- and six-position sizes used here. It stayed out of the build. |

These are local adaptations. The papers use different models and hardware. None of their reported speedups enter the comparison. The experiment makes no priority claim for the scheduling ideas. The service was configured for 1,048,576 positions. The longest measured request contained 133,695 input tokens. We did not run the complete AgentX suite or a million-token prefill.
