# How fast is the first new coding reply after a 132K conversation?

**Median decode rose from 23.20 to 25.42 tokens/s across four unseen questions. All four streamed faster and finished sooner. None reached 31 tokens/s.** The eight measured long continuations also finished sooner. A separate warm-up and one tool-return latency statistic regressed.

[Measured inputs and streams](../measurements/switch-intervals/README.md) · [Recompute all pairs](../analysis/switch_intervals.py) · [Build the engine](../experiments/switch-intervals/README.md) · [中文摘要](zh.md)

![Four first coding requests, with a target interval of 32.26 milliseconds](switch-intervals.png)

## Each coding request gets a fresh server

The [previous test](lookahead.md) had six different questions and two first coding requests per build. This experiment starts a process for **every question and build**. It uses eight processes with the previous release as control. Its 23.20 tokens/s on these four questions is the proper denominator. The earlier 21.17 came from a different workload.

1. Load the same six DeepSeek V4.1 Flash 1214 Q2_K_S shards and DSpark draft on a single MTT S4000 with 48 GiB, a 100 GiB host memory limit and a CPU quota of 15 cores. Use one slot and one streaming request at a time.
2. Warm only the long conversation. Restore its 132,270-token snapshot, run two 132,227-token continuations and repeat the pair twice more.
3. Submit one new coding problem at temperature zero and seed 42. All four prompts reused zero tokens and generated 128. No question was sent to the same process twice.
4. Restore the long snapshot again, run the two continuations and time the entire return. The last process of each build also receives a pair of larger synthetic tool inputs. Stop that process.
5. Reverse the order of the two builds on questions 2 and 3. Leave the OS page cache intact. Use the same client, settings, weights, model arithmetic and draft caps across the comparison.

The [frozen file](../measurements/switch-intervals/frozen34.json) contains the process order, executable and driver hashes, question-set digest and acceptance checks. The four [questions](../scripts/fresh_switch_cases.py) were reserved before tuning. Their text was transferred to the test machine only after the configuration was locked.

## Client results

| First coding request | Input | First text, s | Generation, tok/s | Mean interval, ms | P95 gap, ms | Full HTTP time, s |
|---|---:|---:|---:|---:|---:|---:|
| Python grid transpose | 52 | 5.39 → 3.04 | 21.62 → **24.60** | 46.24 → 40.65 | 210.00 → 186.72 | 11.72 → 8.66 |
| Rust unique character | 55 | 3.25 → 2.77 | 24.63 → **26.71** | 40.60 → 37.44 | 206.98 → 186.05 | 8.86 → 7.98 |
| Go duration parser | 95 | 4.37 → 3.92 | 22.54 → **24.55** | 44.37 → 40.73 | 199.64 → 187.03 | 10.45 → 9.54 |
| TypeScript grouping | 107 | 4.40 → 4.23 | 23.87 → **26.24** | 41.90 → 38.11 | 199.93 → 182.87 | 10.17 → 9.52 |
| Median, with pooled P95 | | **4.39 → 3.48** | **23.20 → 25.42** | **43.14 → 39.38** | **205.07 → 186.69** | **10.31 → 9.09** |

Each measured reply had one nonempty text event per generated token. The rate is 127 divided by seconds between the first and last text events. The mean interval is that time divided by 127. Medians are computed separately. P95 pools the 508 adjacent intervals per build using nearest rank. The large gap between the mean and P95 reflects bursty speculative output. A user can still see a pause of almost a fifth of a second.

The time to first text improved by 20.7%, median mean interval by 8.7%, and median complete response time by 11.8%. Server reads after first text stayed near 9.91 decimal GB per coding request in both builds. The new timeline changes when the work happens. These counters do not establish a reduction in storage traffic during generation.

## Long-context checks

| Measured input | Pairs | Cached tokens | First text, s | Generation, tok/s | P95 gap, ms | Full HTTP time, s |
|---|---:|---:|---:|---:|---:|---:|
| First long reply, 63 output | 4 | 132,159 | 2.58 → 2.38 | 13.58 → 14.32 | 162.62 → 155.10 | 7.16 → 6.71 |
| Second long reply, 44 output | 4 | 132,223 | 1.31 → 1.27 | 13.15 → 13.88 | 162.58 → 154.11 | 4.58 → 4.38 |
| Add 256 tokens, 48 output | 1 | 132,159 | 8.87 → 7.64 | 13.31 → 13.64 | 166.21 → 169.10 | 12.79 → 11.46 |
| Add 1,536 tokens, 48 output | 1 | 132,159 | 28.42 → 25.38 | 12.73 → 13.51 | 165.93 → 154.10 | 32.49 → 29.23 |

Median long decode improved from 13.37 to 14.18 tokens/s. The separate client clock covering restore and receipt of **both** responses decreased from 12.36 to 11.71 seconds. The two larger requests used [AIPerf 0.15.0 synthetic data](../scripts/append_inputs.py) derived from the public AgentX corpus. Each length has one pair. The 256-token case had a P95 pause 2.88 ms longer.

We also checked 24 warm-up pairs. Warm-up HTTP time summed over the four processes rose from 191.04 to 192.08 seconds. The fourth warm-up window took 46.02 vs 59.74 seconds, after the earlier process had run the large tool probes. The other three windows were faster. This design does not isolate the effect of the OS page cache. The measured long-session result covers one repeatedly restored conversation. The configuration allows 1,048,576 positions. The tests do not measure a full-window prefill or the entire AgentX workload.

## What was changed

### 1. Stop downranking experts the GPU can already serve

The old startup rule multiplied the priority of experts with frequent tiled prefill by 35 instead of 1,000. That protected a CPU fallback. The previous release added an exact tiled device implementation. The [new planner](../experiments/switch-intervals/device.patch) removes that penalty only when that implementation is enabled and eligible. It assigns 3,030 of the 3,450 GPU expert triplets from the same nine-task development prior and leaves 420 positions for live routing. The previous allocation used 2,730 and 720. Main KV placement, cache capacity, quantization and input cache policy did not change.

### 2. Let waiting workers yield sooner

The host runs OpenMP workers under a CPU time quota. A worker that spins while the device is busy uses CPU time. We varied the team size and [GNU OpenMP spin count](https://gcc.gnu.org/onlinedocs/libgomp/GOMP_005fSPINCOUNT.html) jointly. The selected profile has 18 workers and 2,200 spins. The quota stays at 15. During the four first replies, median measured CPU usage was 13.11 equivalent cores vs 13.03 before. The cgroup reported throttling in 30 of 218 sampling periods vs zero of 238. More aggressive settings produced longer waits in some cases.

The [Intel GPU hand-off study](https://arxiv.org/abs/2612.10247) motivated testing what host cores do while the GPU works. We also tried warming the next immutable router and hyper-connection weights during an attention projection. The two development questions split the result. We did not measure or change the host uncore clock.

### 3. Finish the independent shared expert while routed experts run

The old path started the shared gate and up projections early but waited until the routed branch ended to finish the shared result. In the [new CPU operation](../experiments/switch-intervals/s31-shared.h), the submitting worker collects the shared gate and up, executes the original CPU activation and Q8 conversion in private scratch space, then runs the shared down projection on the device. Other workers can process the routed branch meanwhile. The result is copied into its normal graph output only at the legal consumption point.

Eligibility checks include tensor shape, type, contiguous layout, source identities, graph output flags and single-use intermediates. The implementation relies on the dedicated process and one active graph. The diagnostic path checked at least 63,590,400 FP32 outputs against the prior shared down projection with zero observed differences.

### 4. Match the query split to the existing reduction boundary

The main query has 32,768 output rows. Its first 11,472 rows already use a distinct reduction on this device. The measured profile gives those rows to the GPU and the remaining rows to the CPU. That replaces the former 19,664-row GPU partition and removes its smaller tail launch. The separate sparse index projection keeps the previous calculation. There is no change to the attention window.

## A kernel that worked in isolation

Two routed positions can request the same expert. The [paired MUSA kernel](../experiments/switch-intervals/twin32.cuh) loads and decodes the weight tile once for both activations. Separate integer accumulators retain the two original four-column partial sums. The first floating-point reduction combines the two halves, followed by offsets two and one, preserving the baseline addition order.

Across the [synthetic matrix sweep](../measurements/switch-intervals/micro/pair32.csv), all 23,044,096 candidate FP32 comparisons matched, including repeated checks. The 128-thread contiguous-store variant was 1.17–1.75× as fast on mapped host output for fully paired jobs. A separate in-model test compared 684,499,456 elements for the mixed launch. That count includes both paired and single rows in affected batches.

Actual routed lists contain singles. A second launch, then a single mixed launch, both failed to improve the complete two-question comparison consistently. At fixed worker and memory settings the extra pairing path moved the two-question median from 21.00 to 20.96 tokens/s. It remains opt-in. The deployed build keeps the shared expert overlap and omits pairing from its timed path.

## Why 31 tokens/s remains open

The client receives 127 post-first-token intervals. At 31 tokens/s the time budget is 4.097 seconds. A target pass emits one token plus the accepted draft positions. The number of passes here is 127 minus accepted proposals. The per-pass costs below divide the first-to-last text window by that count. This includes client-visible waiting, drafting and verification and must not be read as a GPU kernel time.

| Task | Accepted / proposed | Passes | Observed ms/pass | Budget at 31 | Further time cut |
|---|---:|---:|---:|---:|---:|
| Python | 98 / 115 | 29 | 178.02 | 141.27 | 20.6% |
| Rust | 101 / 104 | 26 | 182.86 | 157.57 | 13.8% |
| Go | 98 / 114 | 29 | 178.37 | 141.27 | 20.8% |
| TypeScript | 100 / 107 | 27 | 179.25 | 151.73 | 15.4% |

At four proposals per pass, even accepting four every time requires at least 26 passes. Rust already took 26. Holding the measured average pass cost fixed, that hypothetical best acceptance would give **26.71–27.44 tokens/s** across the four cases. This calculation assumes an unchanged average pass duration. The hardware can behave differently when the workload changes.

[DSpark](https://arxiv.org/abs/2607.05147) uses confidence to choose how far to verify. [EcoSpec](https://arxiv.org/abs/2607.12696) also accounts for marginal expert work in draft selection. Our simpler experiment tried the checkpoint's fifth position, first unconditionally and then after successful blocks with high estimated survival. Both changed the output digest on one of the three development problems. We kept the four-token short cap and two-token long cap. A changed hash shows that an answer changed. The benchmark does not determine which program is better.

## Verification limits

All 38 pairs matched on payload, output hash, actual token counts, cached tokens, event count and draft counters. [Process checks](../measurements/switch-intervals/session-checks34.json) recorded 36 matching snapshot and draft-state restore events. The CPU sampler reused a local variable originally reserved for the individual restore duration. We retained those values as sampling nanoseconds after matching them to the separate CPU CSV and marked the affected standalone restore durations as missing. The independent restore-through-second-response clock and all text arrival clocks were unaffected. The [replay client](../scripts/first_trials.py) now keeps both timers separate.

The [installed build](../measurements/switch-intervals/live34/validation.json) matched all six frozen library digests. Nine separate commissioning responses matched their development references. The original 132,270-token session reproduced all 457,320,868 serialized bytes after restore. Each coding task has one paired result. We checked response equivalence and did not run the generated programs.
