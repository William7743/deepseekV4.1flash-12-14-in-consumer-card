# Can faster expert computation close the gap to 31 tokens/s?

**The candidate decoded every new coding reply faster, but still missed both targets.** The median rose from **24.23 to 26.13 tokens/s** (+7.8%) on one MTT S4000. Go was fastest at 26.82. Every return to the long conversation took longer. We restored the installed build and the exact 132,270-token session. A development configuration reached 31.64 tokens/s on a familiar question and lost on the harder question.

[Build and run](../experiments/pass-cost/README.md) · [Inspect receipts](../measurements/pass-cost/README.md) · [Recompute pairs](../analysis/pass_cost.py) · [中文结果](zh.md)

**A build discrepancy limits the comparison.** I staged a model source file that checked the old `S4_I17_CANDIDATES` name for a long-context scoring optimization. The launch profile sets `S4_CONTINUATION`. A clean rebuild of the public patches exposed the difference. The candidate could therefore miss a fast path for scoring previously selected blocks. The timings below describe that actual build. The [installer](../experiments/pass-cost/apply.py) now preserves the current name by default and supports the measured source as an explicit reproduction option. This source check cannot quantify the flag's performance impact.

![Paired coding speeds and time through two long replies. Coding speed increased and return time increased on every pair.](pass-cost.png)

## Controlled comparison

We locked the [two builds, question digest and order](../measurements/pass-cost/frozen65.json) before loading [the four questions](../scripts/fresh_pass_cases.py) onto the host. Each arm used the same six DeepSeek V4.1 Flash 1214 Q2_K_S files, DSpark draft, greedy decoding, single slot, 2 GiB prompt cache and 1,048,576 configured positions. Each of eight fresh processes started with two pairs of long continuations. Its first coding task used zero cached prompt tokens and produced 128 tokens. Immediately afterwards we restored the same long session and ran two more continuations. Python and TypeScript used the installed build first. Rust and Go reversed the order. We left the operating system page cache intact.

The [installed build](switch-intervals.md) was retested on this question set. The candidate built on the [asynchronous expert path](async-experts.md) and included confidence-based speculation, CPU projection changes, revised rollback handling and conditional sampler copies. This full comparison cannot isolate any single change. The screening control was different and appears below.

| First question | Input | First text, s | Decode, tokens/s | Mean ITL, ms | P95 gap, ms | HTTP, s |
|---|---:|---:|---:|---:|---:|---:|
| Python, expand nested groups | 71 | 3.50 → 3.12 | 24.28 → **26.54** | 41.19 → 37.68 | 180.17 → 171.81 | 9.16 → 8.33 |
| Rust, binary search | 66 | 2.89 → 2.94 | 24.18 → **25.71** | 41.36 → 38.89 | 186.49 → 186.79 | 8.56 → 8.30 |
| Go, read and validate scores | 69 | 2.86 → 2.93 | 25.47 → **26.82** | 39.26 → 37.28 | 179.63 → 182.83 | 8.27 → 8.09 |
| TypeScript, event emitter | 76 | 3.04 → 3.12 | 22.42 → **24.69** | 44.60 → 40.50 | 177.34 → 165.71 | 9.13 → 8.68 |
| Median, P95 pooled | | **2.97 → 3.03** | **24.23 → 26.13** | **41.27 → 38.29** | **181.61 → 179.56** | **8.85 → 8.31** |

All four replies finished sooner, by 1.72 seconds in total. Three waited longer for the first text. Rust and Go also had longer P95 gaps. The first Python control read more weight data before first text than the candidate. These are single pairs. Host activity, cache history and the order of the runs can affect a small difference.

We observed one nonempty text event per generated token. Decode rate is 127 divided by seconds from the first through last text. A request’s mean ITL is that duration divided by 127. P95 is nearest rank over its 127 intervals or the 508 pooled intervals per arm. Medians are computed independently. The HTTP clock includes finalization. The prompt and response hashes, token counts, event counts and cached-token counts agreed across **30 pairs**, comprising 16 warm-ups, 4 coding requests, 8 long returns and 2 tool probes. Only coding proposal counts could differ. The output check compares text only. We did not execute the snippets or grade code quality.

## The long-context cost

Each return uses two inputs of 132,227 tokens. The first reuses 132,159 and emits 63, the second reuses 132,223 and emits 44. All eight decoded more slowly. Both arms recorded zero server read bytes in these eight requests, excluding snapshot restore. The candidate also ran more slowly on long warm-ups. These data do not establish which compiled change caused the slowdown.

| Client observation | Installed | Candidate |
|---|---:|---:|
| Median decode, eight long replies | 14.27 tok/s | 13.03 tok/s |
| P95 long gap | 154.43 ms | 168.30 ms |
| Restore through both replies, median | 11.73 s | 12.72 s |
| Larger tool return, 256 new tokens, first text / HTTP | 7.71 / 11.45 s | 8.34 / 12.37 s |
| Larger tool return, 1,536 new tokens, first text / HTTP | 25.53 / 29.36 s | 25.60 / 29.70 s |

The large probes used [AIPerf-generated input blocks](../scripts/append_inputs.py) with the cached AgentX-derived history. Each size has one pair. The longest input was 133,695 tokens. We did not prefill the million-token window or run the entire AgentX corpus.

In a [separate depth check](../measurements/pass-cost/probe65.json), the six compiled libraries and launch parameters were identical after substituting the profile name. The sole setting change was five versus four target rollback positions. The familiar Rust answer and its two long continuations had the same hashes and draft counts. The return took **12.842 vs 12.738 seconds**, a 0.104 s difference. The four-position experiment started with more cold reads during warm-up. This single non-interleaved pair did not recover the approximately one second lost in the main experiment. The next isolating comparison should keep draft settings and routing fixed while varying one compatible library group at a time.

## Why the fastest setting was excluded

We first screened on two previously used questions. The [screening control](../measurements/pass-cost/control65a/) was the earlier confidence-controlled build. All variants kept four logical positions for the prompt layout. The new builds had five physical rollback positions. We rejected text changes and ranked the remaining choices by the smaller of their two relative speed ratios.

| Configuration | Familiar Rust | Harder coding request | Decision |
|---|---:|---:|---|
| Earlier confidence policy | 30.25 | 17.38 | Screening control |
| Fixed five, correction only on the next step | 29.53 | Output changed | Excluded |
| Fixed five, immediately draft again | **31.64** | 15.98 | 8.0% slower on the harder question |
| Adaptive four or five, correction only after a rejected five | 30.49 | **17.57** | Best weaker result, selected |

The two fixed-width experiments differed in how they handled a miss. Turning correction-only recovery off recovered the previous answer on the harder question, even with five physical positions. The controlled synthetic model had not exposed that divergence. Leave the changes opt-in. A low-level arithmetic check alone does not guarantee identical text when the shapes of later batches change.

## What the next token costs

A 128-token reply leaves 127 intervals and a **4.097 second** generation budget at 31 tokens/s. The server now logs every generation batch, including one-token steps with no draft. A group of visible events can cover multiple passes. The earlier [receipt audit](../analysis/burst_audit.py) found discrepancies on two of twenty streams across all thresholds from 5 to 80 ms. In this new comparison the directly logged counts agree with 127 minus accepted proposals.

| New task | Accepted / proposed | Generation batches | Width-five batches | One-token follow-ups | Observed ms/batch | Required ms/batch |
|---|---:|---:|---:|---:|---:|---:|
| Python | 98 / 121 | 29 | 5 | 0 | 165.00 | 141.27 |
| Rust | 98 / 119 | 29 | 11 | 1 | 170.33 | 141.27 |
| Go | 99 / 114 | 28 | 9 | 1 | 169.11 | 146.31 |
| TypeScript | 95 / 131 | 32 | 5 | 0 | 160.75 | 128.02 |

The mean batch time divides client-visible generation time by the number of batches. It includes drafting, target processing and delivery. Holding that average cost fixed would allow **24, 24, 24 and 25** batches respectively. The observed counts would have to fall by 5, 5, 4 and 7, or their average duration would have to decline by 13.5% to 20.4%. Wider drafts can increase batch cost. The selected candidate took only **two correction-only steps in 118 batches**, so the recovery change alone cannot explain the measured gain.

## Research decisions and implementation

**Keep the accepted prefix.** [The DeepSeek-V4 tree verification study](https://arxiv.org/html/2609.24698v1) describes why the accepted path must agree across the token cache and both compressed attention states. [HybridSpec](https://arxiv.org/html/2611.04055v1) reconstructs accepted state in a different GDN architecture. [ReplaySSM](https://arxiv.org/html/2610.13778v1) keeps a commit boundary for recurrent inputs. These papers motivated a local question about a single chain. If a five-position draft fails late, can the model retain the accepted state without another full pass?

The pinned [DSV4 cache](https://github.com/ggml-org/llama.cpp/blob/1f073164f92910765f9d4bbb1813af7b911f0d12/src/llama-kv-cache-dsv4.cpp) stores undo positions for the most recent microbatch. The [server](https://github.com/ggml-org/llama.cpp/blob/1f073164f92910765f9d4bbb1813af7b911f0d12/tools/server/server-context.cpp) takes a checkpoint if a proposal exceeds the available rollback depth. With five proposals, four undo positions and at least one accepted proposal, the rejected suffix is at most four positions. The [optional partial trim](../experiments/pass-cost/pc-suffix.h) checks both cache cursors, the full six-input batch, the model pair and the sampling mode. A complete rejection at depth four must retain the original fallback.

**Separate two uses of one setting.** The pinned [DeepSeek-V4.1 graph](https://github.com/ggml-org/llama.cpp/blob/1f073164f92910765f9d4bbb1813af7b911f0d12/src/models/deepseek41.cpp) uses the rollback count in prefill row selection, mask generation and reuse checks. The cache also uses it to decide the final microbatch size. Increasing it can change what is computed on the prompt. Our [layout patch](../experiments/pass-cost/layout.patch) keeps the old four-position padding and minimum five-row tail while retaining five physical undo positions. For a standard causal sliding window of W and final position j, the previous layout preserves rows starting at j−W−3. After undoing five positions the next query is j−4. Its oldest visible row is (j−4)−W+1, the same position. This reasoning relies on the pinned single-sequence layout and does not authorize reducing a model’s attention window.

**Charge for the next step.** [ForeSpark](https://arxiv.org/html/2611.13442v1) explicitly includes drafting and target time in the scheduling decision. The earlier profile could spend a full block drafting a fifth token even when the confidence test dropped it. After a rejected five-position draft the new optional [correction step](../experiments/pass-cost/server.patch) feeds the verified correction alone on the following pass, then resumes ordinary drafting. We also skip a sampler clone when the target cannot enter checkpoint replay. The original clone remains available whenever replay is possible. These are local policies. No ForeSpark predictor was trained.

**Reuse activations across two output rows.** [QIGen](https://arxiv.org/html/2307.03738v1) studies register pressure and blocking for quantized matrix-vector products. [T-MAC](https://arxiv.org/html/2407.00088v1) shows why data layout can dominate the cost of low-bit arithmetic. In our [Q2_K kernel](../experiments/pass-cost/pc-kernel.h), one AVX-512 accumulator carries two separate sets of eight FP32 lanes. Pairing a row with the corresponding row in the other half of the tile creates two sequential reads. Integer halves combine within each row. Both FP32 multiply-add steps and the final reduction retain the previous arithmetic order. The GPU kernel and stored weight layout are unchanged.

## What passed locally

These tests used synthetic data and an Intel Core i5-1135G7 on Windows. The S4000 server has a different CPU and compiler.

* The partial rollback check reproduced 2,549,440 follow-up scores byte for byte against a clean prefix across 620 cases. Replaying batches of different shapes produced small floating-point differences. All 9,920 tested greedy choices matched.
* Of 215 distinct prompt and model pairs, raising depth alone changed 16 serialized states. Preserving the old layout matched all 215. Across five rejection lengths this arm checked 1,075 cases, including immediate checkpoint restoration after a rollback. Changing only the discarded token IDs never changed the checked continuation. The largest absolute follow-up score difference against a clean prefix was 0.00000670. No winning token changed.
* Across [384 synthetic streams](../measurements/pass-cost/states/streams.csv) from eight server policies and 48 inputs, generated IDs and text hashes matched ordinary greedy decoding. The five-snapshot layout eliminated all 2,018 checkpoint restorations but increased generation positions from 17,060 to 23,764 on these deliberately low-acceptance fixtures. Adding the one-token correction rule reduced the count to **14,887** while keeping 4,269 generation batches. This reduces evaluated positions by 12.7% on the synthetic inputs. Its effect on hardware throughput depends on the cost of each batch.
* In two four-worker [CPU-only sweeps](../measurements/pass-cost/micro/), median Q2 speed ratios across the 24 shape and alignment cells were 1.34× and 1.37×. Dense Q8 showed inconsistent gains and stayed out of the server. On the server host, 89,712 outputs matched the scalar and existing vector implementations. The [full-model verification run](../measurements/pass-cost/proof65a/events.txt) compared at least **79,419,392** routed FP32 outputs with no mismatch. The timed runs disabled the duplicate calculation.

The hardware checks took [23 minutes 46 seconds](../measurements/pass-cost/depth-checks65.json), including build work and returning the service. All 457,320,868 bytes of the saved 132,270-token session matched. The results support further investigation of the Q2 kernel in isolation. Keep the combined profile experimental.
