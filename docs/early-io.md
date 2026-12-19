# Do earlier expert reads shorten the first coding reply?

**Keep the new reader off by default.** On one MTT S4000, starting reads on the compute threads reduced median decode speed from **25.55 to 24.71 tokens/s** on the same candidate build. Empty I/O polls fell 87%, yet both replies took longer. Six submission threads reached **26.96 tokens/s** on a separate Go request and added 0.35 seconds to the complete reply. No request reached 31 tokens/s. No candidate passed the long-context checks against the installed build.

[Implementation and reproduction](../experiments/early-io/README.md) · [Measurements](../measurements/early-io/README.md) · [Audit code](../analysis/early_io.py) · [中文结果](zh.md)

![Matched comparisons of coding rate and time to complete the reply, with the Go follow-up kept separate](early-io.png)

## What changed

[MiniMax’s MFlashKV](https://arxiv.org/html/2612.09588v1) schedules reads for KV blocks selected ahead of use. Our [first CPU experiment](../experiments/early-route/README.md) identified operations within the same DeepSeek layer that do not need the final expert selection. We used that interval to submit reads for **expert weights** from the existing local GGUF files.

1. The original router selects six experts per position. The graph schedules the independent mixing branch after selection. A graph reuse check protects the boundary at position 4,096.
2. The [MUSA bridge](../experiments/early-io/cpu-only68.cuh) checks the host-side GPU slot table. It returns unallocated experts only when the device bank is full. Other experts stay on the ordinary path. There is no router prediction or new transfer of IDs from the GPU.
3. The [reader](../experiments/early-io/early68.h) reserves current hits, deduplicates expert IDs across speculative positions, then submits needed projections using the existing native Linux AIO queue. The actual CPU assignment determines which worker can consume the returned weights. Unmatched plans drain safely.
4. The follow-up uses [six helpers](../experiments/early-io/submit69.h) for submission. They join before the ordinary gate dispatch and release their resources at the request boundary.

The 132K continuations retain the original order. Both candidates used the corrected attention selector from the [previous build investigation](pass-cost.md). All 12 processes, including the two verification processes, logged the continuation pruning path. We did not isolate the flag in a separate test here.

## Primary experiment

DeepSeek V4.1 Flash 1214 Q2_K_S and the same DSpark companion ran on a 48 GiB S4000 with a Xeon Gold 6430, a 15-core quota and a 100 GiB host limit. The model configuration allowed 1,048,576 positions. We restored the same 132,270-token snapshot for two pairs of long continuations, then sent one previously unseen coding prompt with no cached prompt tokens. Immediately afterward we restored that conversation and measured two more continuations. The [timing protocol](../measurements/early-io/frozen68.json) used a fresh process per prompt and configuration, with the order reversed on the second prompt.

**The comparison that isolates read timing is Normal versus Early.** These arms use the same candidate libraries, graph reordering, adaptive draft policy and 1,536 projection buffers. The installed reference uses a four-proposal limit and a different CPU and storage implementation. Differences from that reference include the entire candidate stack.

| First coding request | Configuration | First text, s | Decode, tok/s | Mean ITL, ms | P95 gap, ms | HTTP, s |
|---|---|---:|---:|---:|---:|---:|
| Python · 59 inputs | Installed | 3.07 | 22.41 | 44.63 | 189.67 | 9.04 |
| | Normal | 2.79 | **25.25** | **39.60** | 167.87 | **8.20** |
| | Early | 3.32 | 24.94 | 40.09 | **161.69** | 8.80 |
| Rust · 73 inputs | Installed | 3.56 | 23.10 | 43.29 | 182.52 | 9.37 |
| | Normal | 3.54 | **25.85** | **38.69** | **162.35** | **8.85** |
| | Early | 3.57 | 24.49 | 40.84 | 171.86 | 9.15 |

Both candidate configurations agreed on the entire output text, usage, event counts, draft counts and accepted tokens on all 14 paired requests including warm-ups. The installed build produced the same text as both candidates on these two problems. The Rust draft totals differed by one between the installed and candidate builds. All coding answers used 128 output tokens. We checked output equality without executing the programs. Functional code quality remains unassessed.

### Returning to the 132K conversation

| Metric | Installed | Normal | Early |
|---|---:|---:|---:|
| Median first coding decode, tok/s | 22.75 | **25.55** | 24.71 |
| Median within-reply mean ITL, ms | 43.96 | **39.14** | 40.47 |
| Pooled P95 coding gap, ms | 188.23 | **167.87** | 168.01 |
| Median coding HTTP duration, s | 9.20 | **8.53** | 8.98 |
| Median across four long replies, tok/s | **14.83** | 14.64 | 14.69 |
| Median time to restore and finish both long replies, s | 11.232 | **11.222** | 11.229 |

The early version finished both long replies about 3 ms sooner than the installed build on this summary, but its long decode rate was **0.94% lower**. Our deployment criterion requires both measures to hold or improve. The sample is small, and the difference is within a range where normal run-to-run variation could matter. This test cannot establish non-regression.

### Where the saved waits went

| Matched coding request | Async reads, normal → early | Empty polls | Server reads after first text, GB | Verification passes | Observed ms/pass, normal → early | Needed at 31 |
|---|---:|---:|---:|---:|---:|---:|
| Python | 2,516 → 2,517 | 1,564 → 192 | 9.53 → 9.53 | 32 | 157.15 → 159.13 | 128.02 |
| Rust | 2,778 → 2,780 | 2,125 → 273 | 10.55 → 10.76 | 31 | 158.50 → 167.31 | 132.15 |

All 5,297 early submissions in the primary timing runs completed and went to the intended CPU owners. The reader submitted them a mean of 368 µs and 389 µs, respectively, before reaching the original gate dispatch. That lead measures how early the system submitted a descriptor. The read could still be in progress, and the intervals from multiple descriptors overlap.

The completion collector saw 465 empty polls instead of 3,689. The extra work to check residency, reserve slots, synchronize workers and submit I/O still happens. A poll count measures how often the collector got no events. It cannot tell us how much user-visible waiting disappeared. The two arms performed almost the same number of reads. This study did not time every individual component.

## Separate Go follow-up

We froze the [Go question](../scripts/fresh_helper_case.py) and [second plan](../measurements/early-io/frozen69.json) after the primary experiment. This question had 68 input tokens. It was the first coding request in each fresh process. The order was normal, helpers, installed and early. The final arm fit inside the remaining budget.

| Candidate, same output | First text, s | Decode, tok/s | Mean ITL, ms | P95 gap, ms | HTTP, s | Long decode, tok/s | Restore and two replies, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Normal | **3.17** | 26.64 | 37.54 | 178.73 | **8.35** | 14.59 | **11.152** |
| Early | 3.78 | 26.82 | 37.29 | **170.89** | 8.91 | **14.75** | 11.236 |
| Helpers | 3.60 | **26.96** | **37.09** | 174.85 | 8.70 | 14.57 | 11.183 |

All three candidate versions accepted 98 of 116 proposals. The helpers submitted 2,900 reads. The leader spent 386.7 ms in submission joins across 1,159 plans, including synchronization overhead. Generation improved by 1.21% over normal on this single observation. The first text was 0.42 s later, and the complete reply was 0.35 s later. We cannot attribute the first-text difference to a single operation.

**Output mismatch.** The [installed Go response](../measurements/early-io/r3xbase/exposure.jsonl) measured 25.46 tok/s, with 99 of 111 draft tokens accepted. Its text hash differs from the [normal](../measurements/early-io/r3xlate/exposure.jsonl), [early](../measurements/early-io/r3xnew/exposure.jsonl) and [helper](../measurements/early-io/r3xflow/exposure.jsonl) responses. We excluded this reference from the matched speed comparison. Changing submission timing alone did not change the text. The cause of the cross-build difference is unresolved.

## Decision and remaining gap

The fastest reply needed 29 verification passes to cover 127 intervals. With that acceptance rate, 31 tok/s requires **141.27 ms/pass** versus **162.42 ms/pass** observed. Holding pass cost constant would require at most 25 passes. The 31 tok/s target corresponds to a mean ITL of 32.26 ms and does not cap individual pauses.

Keep the new policies experimental. A useful next test would measure the time from the first missing projection until the last dependent tile is ready, alongside draft and dense compute time. Resolve the cross-build Go mismatch before attributing a result to identical generation. The [final receipt](../measurements/early-io/completed68.json) records 836 seconds from build start to the final process exit, no pre-existing service, no trial left running and a byte-identical saved snapshot. This was a single-client switch test with restored history. We did not run a full AgentX replay or a million-token prefill.
