# How long does the next reply take at 132K?

On one 48 GiB MTT S4000, the optimized server completed a 63-token reply in **8.07 s** and a 44-token reply in **6.76 s** with the guarded prefill policy. Both inputs were 132,227 tokens, of which 132,159 were already available. The comparison starts at the HTTP request. Preparing and restoring the conversation are separate operations.

The same changes had a much smaller effect on short chat. No measured general-purpose workload reached 70 tokens/s. The test used the original six DeepSeek V4.1 Flash 1214 Q2_K_S files and the original DSpark companion. It held the draft limit at two, used one slot, 14 CPU workers, 100 GiB of host memory and a configured context of 1,048,576. The largest **measured input** in this comparison was 132,227.

[Reproduce the build and run](../experiments/continuation/README.md) · [Redacted measurements](../measurements/continuation/) · [Offline verification](../analysis/continuation_report.py)

## Verification after deployment

The fixed guarded build ran without a mutable control file. We checked the loaded CPU, model, server and device libraries, restored the same private slot before each pair and sent five pairs. All [ten streamed replies](../measurements/continuation/live/confirm.jsonl) reproduced the guarded control's input and output hashes, token counts, prefix reuse and draft counters. The final [slot restore](../measurements/continuation/live/restore.json) loaded 132,270 positions in 1.61 s.

| Output | First decode | First process reads | Warm decode | Warm interval | Warm P95 gap | Warm TTFT | Warm TTOT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 63 tokens | 2.96 tok/s | 57.36 GB | **13.04 tok/s** | 76.68 ms | 168.98 ms | 3.33 s | 8.09 s |
| 44 tokens | 4.93 tok/s | 25.20 GB | **12.55 tok/s** | 79.69 ms | 168.03 ms | 3.34 s | 6.78 s |

The warm columns use the final three pairs. Each had zero measured storage reads. Across all five pairs the pooled P95 gaps rose to 667 and 420 ms respectively. This deployment check has no internal control. Use the paired experiment below for speedup claims.

## The long continuation experiment

The workload uses three consecutive calls from the [public AgentX trace excerpt](agent-ttot.md#reproduce-and-check). AIPerf 0.15.0 generated synthetic text from the block IDs. We saved an existing conversation at 132,270 positions with four checkpoints. Each trial restored that same snapshot once and sent the two follow-ups sequentially over the [streaming HTTP client](../scripts/continuation.py). The first reply was fully drained before sending the second. Both prompts left 68 positions to evaluate. This measures a restored continuation. It covers neither the original arrival schedule nor the complete AgentX corpus.

Mode 0 uses the existing dispatch paths in the same graph and process. Mode 127 enables the seven new paths. Each cell below compares 0 → 127 within one prefill policy. All pairs had zero additional process storage reads during the timed requests. The guarded run used two pairs per reply. The wide release used four. Both settings in each pair had identical payload and text hashes, prompt, cached, output, draft and accepted counts, and event counts.

| Policy and output | TTFT, s | Mean token interval per reply, ms | P95 event gap, ms | Decode, tokens/s | TTOT, s |
|---|---:|---:|---:|---:|---:|
| [Guarded, 63](../measurements/continuation/guarded/long.jsonl) | 5.04 → 3.27 | 91.99 → 77.30 | 201.3 → 171.3 | 10.87 → **12.94** | 10.75 → **8.07** |
| Guarded, 44 | 5.07 → 3.27 | 95.52 → 80.83 | 201.8 → 170.0 | 10.47 → **12.37** | 9.18 → **6.76** |
| [Wide, 63](../measurements/continuation/release/release.jsonl) | 4.91 → 3.06 | 102.67 → 85.59 | 205.6 → 170.0 | 9.74 → **11.68** | 11.28 → **8.38** |
| Wide, 44 | 4.89 → 3.01 | 101.78 → 84.95 | 207.7 → 172.7 | 9.83 → **11.77** | 9.27 → **6.67** |

The four paired reductions in the wide profile ranged from 16.94 to 17.42 ms per token on the first reply and 16.69 to 17.15 ms on the second. A [separate instrumented build with tracing off](../measurements/continuation/diagnostic/control.jsonl) also improved both replies, reaching 11.57 and 11.74 tokens/s. These few repeats test stability for two continuations. They do not describe a distribution across users.

### What changed the answer?

The prefill policy affected which calculation was used for heavily reused experts. `wide` allows resident expert projections to run on the GPU during a long prefill. In `guarded`, groups containing at least eight positions per expert retain the CPU tile calculation. Both versions keep the same weights. The two policies can change floating-point accumulation, subsequent routing, draft acceptance and generated tokens. Changing this switch also changes the prefill offload limit. Absolute rates across policies are therefore unsuitable for a controlled speedup claim.

- The guarded short-chat and coding checks reproduced the [previous deployment](../measurements/decode/cert1/) on 8/8 and 4/4 requests, including output hashes, token usage and proposal counters. The diagnostic wide process matched 8/16 and 0/8 of those historical checks. Both control and optimized modes exhibited the same differences.
- The wide profile reproduced the previous two short AgentX trace outputs. The guarded profile produced different answers on both. Each profile repeated its own outputs in all eight fixed native runs. There is no evidence here that either answer is semantically better.
- The guarded long answers stayed stable across preparation, intervening short and coding requests and a return to long context. The [wide preparation](../measurements/continuation/release/warm.jsonl) changed from cold to warm. The [earlier live server](../measurements/continuation/stages/prior-service.jsonl) also had a different output pair. We compare only inside a fixed, matched group.
- An early [tool lookup](../measurements/continuation/checks/trial-lookup.jsonl) completed its three steps. A separate [edit fixture](../measurements/continuation/checks/repeat-edit.jsonl) requested the wrong next tool in both mode 0 and mode 3. A matching answer hash cannot establish task correctness.

### Three reasons the user may wait longer

**Cold experts.** The first guarded request read 64.19 GB and finished in 45.41 s. The second read 32.30 GB and finished in 28.24 s. On the first wide pair the corresponding reads were 72.88 and 28.45 GB. These are individual restarts with different cache histories. They are retained in the setup files. Zero reads later means Linux charged the process no additional storage reads during the request.

**Restoring the session.** The wide release took about 1.8 s per restore, before the first request. Charge this once if the application explicitly restores a slot before the pair. The reported TTFT and TTOT start after the restore. A user opening a new conversation or rebuilding the context has a different cost.

**Another cache can win.** After intervening workloads the [return check](../measurements/continuation/guarded/return.jsonl) stopped when the second call reported 132,223 cached tokens instead of 132,159. The two formatted prompts share only 132,162 tokens with each other. A process with a 2,048 MiB prompt cache may have its own earlier copy of each branch. We did not establish which entry supplied the reuse. The [separate repeat](../measurements/continuation/guarded/confirm.jsonl) used four uncached tokens per call. It stays outside the 68-token comparison. The pair filter retains two zero-read pairs on the first reply and four on the second.

## What the implementation saved

1. **Score only eligible blocks.** The model already selects 2,048 blocks of eight keys in the upstream step. The [model graph patch](../experiments/continuation/cpu.patch) makes those IDs an explicit dependency. The second-stage scorer computes 16,384 positions out of 132,352 on the measured deeper layers. It keeps the original downstream mask, second selection and gather. A heap cutoff skips definite losers in the pinned libstdc++ top-k order.
2. **Reuse historical keys safely.** On four earlier layers, a [device mirror](../experiments/continuation/s4-cont-memory.cuh) stores just the 128-wide FP16 index keys. Workers compare each current row against its host image, including after a slot restore. A changed range is uploaded before scores are used. The lock covers the last CPU reader. This uses spare VRAM and leaves all 3,450 expert slots available. The main KV remains on the host. No answer is cached by these kernels.
3. **Reduce prefill copying and softmax work.** A layout and lifetime check lets the CPU [pack directly](../experiments/continuation/s4-cont-pack.h) into the concatenation. The [sparse prefill change](../experiments/continuation/s4-cont-sp4.h) continues the per-head work on this host, shares which keys are visible and preserves the original 64-column reduction tiles. On 64-position prefill the [two-graph trace](../measurements/continuation/operators/sparse.csv) recorded 727.19 → 232.36 ms for attention. The corresponding first-token comparison is in the [three-mode receipts](../measurements/continuation/stages/sparse-confirm.jsonl).
4. **Reuse eight rows across neighboring heads.** In [decode attention](../experiments/continuation/s4-cont-panel.h), each CPU worker converts eight visible keys once and applies them to its contiguous set of heads. The kernel preserves the dot-product reduction, online maximum updates, value order, sinks and final normalization. The explicit loop unrolls are important on the tested compiler.

| Diagnostic build | Index scoring, ms | Attention, ms | Main graph subtotal, ms |
|---|---:|---:|---:|
| [Control](../measurements/continuation/operators/sparse.csv) | 36.41 | 27.53 | 174.71 |
| First six changes in the same process | 11.27 | 27.34 | 147.66 |
| [First integrated attention loop](../measurements/continuation/operators/looped.csv) | 11.88 | 73.12 | 200.46 |
| [Explicit register loops](../measurements/continuation/operators/unrolled.csv) | 11.59 | 22.26 | 142.68 |

Each row averages 52 three-position target graphs, measured with tracing enabled in separate requests. The subtotal sums recorded operations of at least three microseconds on worker zero, including waits. The draft, other graphs, sampling and client delivery add time. The last two rows come from different processes.

**The standalone test gave the wrong deployment decision.** The first integrated loop was slower on the full model. A 640-visible-key test linked against the server CPU library reproduced the problem at 1,808 μs. In the [corrected library](../measurements/continuation/checks/unrolled.csv), the same shape took 476 μs against 674 μs for the original. These are the means of forward and reverse median times for three positions. The outputs matched bitwise. On the [full requests](../measurements/continuation/diagnostic/panel.jsonl), enabling just that corrected stage reduced the two median intervals by about 2.9 ms each. The [first version](../measurements/continuation/stages/looped-panel.jsonl) had added about 22 ms.

**Other trials.** The GPU attention prototype matched the tested inputs but host transfers and synchronization outweighed the savings. Pairing repeated expert slots and changing the output kernel had no compelling lead. The [67% routing trial](../measurements/continuation/stages/experts-mixed.jsonl) also changed the projection launch shape. It saved less than 0.5 ms per token on each reply, while P95 gaps rose. We retained the 54% decode target. These results apply to this device, model and cache history.

**Proposal limit.** A [separate sweep](../measurements/continuation/widths/) ran the long and coding tests with limits 2, 3, 4, 5 and then in reverse. Short chat stopped at 4. All answer hashes were stable within each task. Proposal and acceptance counts varied as expected. For the 128-token coding reply, limit 4 yielded 17.24 tokens/s versus 16.52 at limit 2, but the pooled P95 gap climbed from 163 to 229 ms. The long replies had the lowest P95 gaps at limit 2. The amount of storage traffic varied, so we retained all runs and use these observations only to choose a default. The width experiment used a diagnostic draft library. The live server uses the original library and two proposals.

## AIPerf measured a different workload

The [native AIPerf 0.15.0 recipe](../scripts/agentx.sh) uses the AgentX scenario with local WEKA excerpts and overrides. One lane submits two overlapping requests to the same single server slot after a warm-up. The server reports **399 → 25** and **399 → 24**, with 395 cached positions in both. Use the server usage fields for this count. AIPerf's separate input sequence length field displayed 400. The run includes queue time. This small diagnostic uses different settings from the published leaderboard.

| Fixed native replay | Zero-read pairs | Mean ITL per run, ms | Mean request latency per run, ms | Aggregate output, tokens/s |
|---|---:|---:|---:|---:|
| [Wide](../measurements/continuation/agentx/wide.jsonl) | 4/4 | 63.72 → 61.90 | 2,871 → 2,829 | 13.12 → 13.40 |
| [Guarded](../measurements/continuation/agentx/guarded.jsonl) | 3/4 | 78.18 → 75.29 | 3,327 → 3,194 | 11.30 → 11.76 |

These are medians across retained runs of the AIPerf summary values. The excluded guarded pair had 420,671,488 process read bytes on the optimized side. Using all four guarded pairs gives 78.05 → 75.42 ms. The denominator for aggregate output includes the AIPerf observation window. It differs from the rate between first and last output in the HTTP continuation test.

The [initial unpinned runs](../measurements/continuation/agentx/unpinned.jsonl) did not verify request hashes and recorded 53–68 GB of process reads on the four instrumented repeats. Reusing a reference benchmark ID stabilizes the generated cache marker in this AIPerf version. A 30-second pilot then admitted four measured requests. We kept a one-second admission window with a long drain period and verified exactly two completed requests with zero errors in every retained run. All three payload and response digests matched within each policy. The setup files are separate.

## How to read the numbers

- **TTFT** runs from starting the local HTTP request to the first nonempty content event. **TTOT** runs through reading the complete response body.
- **Mean token interval per reply** = (last content timestamp − first content timestamp) / (output count − 1). Each counted event must correspond to one output token on these probes. **Decode tokens/s** = 1,000 / interval in ms. Compute both per reply and take their medians independently.
- **P95 gap** is the nearest-rank 95th percentile of the pooled individual content-event gaps for a given reply index and setting. Speculative decoding can deliver multiple tokens in a burst. A 77 ms average interval can coexist with a 171 ms P95 pause.
- **Paired filter.** Order trials, pair adjacent ones, and compare every request index against its first control. Remove a pair for that index if either member changes the request, answer, length, cache count, event count, draft or acceptance counts, or has nonzero process reads. Retain every attempt in the source files. Native replays use a separate check on each entire AIPerf run.
- With two draft positions the ceiling is three verified tokens per step. Reaching 70 tokens/s would require at most 42.86 ms for an entire step even at perfect acceptance. The sampled main graph subtotal alone was 142.68 ms. This comparison describes the present implementation and workload.

```bash
python3 analysis/continuation_report.py
python3 analysis/continuation_report.py --json
python3 analysis/continuation_pairs.py measurements/continuation/release/release.jsonl --pairs
python3 -m unittest discover -s analysis -p 'test_continuation*.py'
python3 -m unittest discover -s scripts -p 'test_continuation*.py'
```
