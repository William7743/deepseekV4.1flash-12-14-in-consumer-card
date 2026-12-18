# Can MiniMax’s storage scheduling idea speed up the first coding reply?

**All four new coding replies finished sooner. None reached 31 tokens/s.** On one S4000 the installed control and combined candidate produced identical text. Median decode changed from 22.33 to 24.34 tokens/s. Median per-reply mean interval was 44.80 → 41.16 ms. Pooled P95 moved in the other direction, 202.05 → 208.16 ms. The long return took about 79 ms longer. We left the original service live.

[Reproduce](../experiments/async-experts/README.md) · [Timing records](../measurements/async-experts/README.md) · [Recompute the metrics](../analysis/async_experts.py) · [中文结果](zh.md)

![Each of the four replies completed sooner and had longer P95 pauses.](async-experts.png)

## First coding request after 132K tokens

Both arms ran DeepSeek V4.1 Flash 1214 Q2_K_S with DSpark and one streaming client. We froze [the builds and order](../measurements/async-experts/frozen52.json) before the [four questions](../scripts/fresh_io_cases.py) were transferred. Each question and build started a fresh process. Each process handled two pairs of long continuations, its first coding question and an immediate long return. The control ran first for questions one and four. This is an independent cohort. The earlier three-pair evaluation had different questions and machine conditions.

| Task | Input | First text, s | Decode, tok/s | Mean ITL, ms | P95 gap, ms | Full HTTP, s |
|---|---:|---:|---:|---:|---:|---:|
| Python, merge intervals | 78 | 3.54 → 3.48 | 22.05 → 23.23 | 45.35 → 43.05 | 199.92 → 205.16 | 9.75 → 9.40 |
| Rust, check brackets | 61 | 3.45 → 3.19 | 24.36 → 25.89 | 41.06 → 38.62 | 200.15 → 202.82 | 9.11 → 8.55 |
| Go, rotate a slice | 69 | 3.42 → 3.40 | 22.60 → 23.32 | 44.25 → 42.88 | 201.12 → 211.73 | 9.47 → 9.29 |
| TypeScript, column labels | 75 | 3.69 → 3.75 | 22.05 → 25.35 | 45.36 → 39.44 | 208.35 → 217.31 | 9.89 → 9.20 |

Each code prompt reused zero prompt tokens. Each reply generated 128 tokens and 128 nonempty text events. The rate is 127 divided by the seconds between first and last text. The mean interval is that elapsed time divided by 127. P95 uses nearest rank over 127 gaps per question or 508 for the pooled result. Complete HTTP time includes finalization. We checked output hashes and token counts. We did not execute the programs.

Median first text changed from 3.50 to 3.44 seconds. Median full HTTP time fell from 9.61 to 9.24 seconds. In all four cases the P95 pause grew, despite the decrease in the mean interval. The next useful comparison would hold drafting fixed while measuring how much of the storage wait remains visible after overlapping computation.

On returning to the long conversation, median decode over eight responses was **12.918 → 12.916 tok/s**, P95 was 171.91 → 170.89 ms and median elapsed time from initiating the restore through the second complete HTTP response was **12.868 → 12.947 s**. Both long metrics had to hold or improve. This condition failed. With one pair per task this check is a conservative deployment decision. We cannot establish statistical significance.

## Why the pass budget still matters

| Task | Read GB during generation | Accepted / proposed in candidate | Candidate passes | Observed ms/pass | Required ms/pass for 31 |
|---|---:|---:|---:|---:|---:|
| Python | 10.78 → 10.11 | 98 / 120 | 29 | 188.52 | 141.27 |
| Rust | 9.27 → 9.56 | 102 / 113 | 25 | 196.19 | 163.87 |
| Go | 12.32 → 12.44 | 99 / 115 | 28 | 194.50 | 146.31 |
| TypeScript | 12.90 → 12.07 | 102 / 112 | 25 | 200.37 | 163.87 |

The budget per pass is 127,000 ÷ (31 × observed passes) in milliseconds. One verification can emit a bonus token in addition to the accepted proposals. Even with five proposals accepted every time it would take at least 22 passes. That gives a 186.22 ms budget per pass. The measured pass costs were 188.52–200.37 ms. Even ideal acceptance would miss the target at those costs. This counterfactual holds pass cost fixed. Changing draft width can also change cost, and the current controller sometimes chooses four proposals.

The candidate completed **11,517 of 11,517 asynchronous reads** over 9,292 harvests. Memory headroom kept all four trials at the original 1,104 frames. This round cannot establish the benefit of a larger buffer pool on new questions. Server read bytes also include synchronous paths. The test combined expert scheduling, I/O and speculation, so it cannot assign the entire gain or loss to the storage engine.

The [integrity record](../measurements/async-experts/verify-io52.json) confirms 24 paired context and draft restores across 8 independent periods. The two additional GPU sessions used 1099 seconds in total. Wall time including the gap and return to service was 1143 seconds. The saved 132,270-token session was identical after each return.

## What transfers from MFlashKV

[MiniMax's announcement](https://www.minimax.io/blog/mflashkv-open) describes a storage engine for historical KV blocks. In [the paper, sections 4–7](https://arxiv.org/html/2612.09588v1), MiniMax-M4 learns to choose its final sparse-attention blocks two layers early. The engine can issue those reads, return the accelerator to useful work, and finish them before attention consumes the blocks. The planner also uses recent prefill selections to populate a shared cache. Simply guessing the next layer’s blocks without correction can change the answer.

The [MUSA build](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/musa/Makefile) specifies mp_31. The [requirements](https://github.com/MiniMax-AI/MFlashKV#build) include S5000 and an mlx5 RoCEv2 path. Our S4000 has mp_22. The container exposed a mounted XFS filesystem and no RDMA device directory or dedicated MFlashKV target. We left the SSD controller, drivers and network configuration untouched. No remote NVMe service ran here.

Our local implementation borrows the separation between [submission and completion](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/musa/batch_kernels.mu). It uses Linux native asynchronous reads from an existing immutable GGUF file. **The data is expert weights.** This checkpoint lacks MiniMax’s trained two-layer indexer. We wait for the actual expert IDs, collapse repeated assignments, submit a missing matrix once, and let its worker take a different job. Results become eligible only after a verified completion. The code checks the byte count on each I/O. Read errors fall back to the original mapping. We never skip an expert, change the router, shrink the KV window or substitute predicted weights.

The distinction matters. In the [first four-question test](routed-flow.md), the already cached long replies needed virtually no disk reads during generation. A new coding reply could need over 10 GB of weight reads. Moving KV history onto this filesystem would not address those reads.

## What the development runs established

We used earlier coding questions and the previous routed-flow candidate for screening. The later blind comparison uses the installed control and independent prompts. The two comparisons have separate denominators.

| Development setting | First request, tok/s | Harder request, tok/s | Harder request, decode GB |
|---|---:|---:|---:|
| Previous four-position candidate | 27.40 | 15.87 | 12.17 |
| Tail-aware cache with synchronous reads | 27.43 | — | — |
| Adaptive pool and asynchronous reads | 26.91 | 15.92 | 10.38 |
| Same I/O path plus confidence gating | 27.00 | 15.93 | 10.52 |

The early request stayed at the original 1,104 buffers in all timed development probes. On the harder request the asynchronous path admitted 1,371 frames. It saved about 1.78 GB of generation traffic, with a speed change of only 0.05 tokens/s. The costs that matter are the read delays still exposed after overlapping work, CPU coordination and time per verification pass. Total bytes alone were a weak guide.

The extra draft policy scores a fifth proposal using the existing confidence head and past acceptance in the current request. It keeps the target’s rollback capacity at four and allows the original checkpoint fallback on rejection. On the first development problem it accepted 104 of 105 candidates. The earlier four-position candidate accepted 101 of 104. Three fewer target passes still did not win on time. No proposal cap or confidence setting was tuned on the new questions.

### What was verified

* A read-only [Linux test](../experiments/async-experts/check52.c) compared 154 successful projection reads byte for byte. It also exercised one short completion and one refused submission with safe fallbacks.
* An [in-model check](../measurements/async-experts/proof52a/events.txt) completed 2,456 asynchronous reads and compared 24 complete aligned buffers with the synchronous path. It also checked the previous routed, projection and weighted-reduction optimizations.
* Across nine calibration histories a [simulation](../measurements/async-experts/micro/sim51.csv) estimated 5,835 misses at the old bonus and 5,791 at the selected bonus, both with 368 triplet slots. At 512 slots it estimated 5,097 misses with the new policy. Those counts use a simplified residency model. The actual code works per projection and expands only within measured memory headroom.

The input archive uses a restored 132,270-token session. The measured long requests contain 132,227 tokens each, with the same cached lengths in matched comparisons. The configured server window remains 1,048,576 positions. The measurement does not cover million-token prefill, full AgentX or code correctness.
