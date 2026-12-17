# Returning to code after a 132K conversation on one S4000

**All 12 immediate returns to a learned Python workload cleared 21 decode tokens/s.** The median was **22.39**, the minimum **21.99**. In the same two processes the long branches held **13.48** and **12.98 tokens/s**. The first encounter with the Python question in a long-first process ran at **5.98**. A new programming problem can select different experts and read gigabytes from storage.

[Reproduce the run](../experiments/adaptive/README.md) · [Verify every measurement](../analysis/adaptive_report.py) · [Read the data](../measurements/adaptive/README.md)

## The comparison

This table pools six alternating returns in each of two independent server starts. The two test orders were [code first](../measurements/adaptive/staged-code/cross.jsonl) and [long first](../measurements/adaptive/staged-long/swap.jsonl). Their coding medians were 22.29 and 22.41 tokens/s. Both recorded **zero server storage reads during the measured coding requests**, including prefill. The planner had already observed each workload. Both starts used the same staged build, with no compiler running during either timing window.

| Measured immediately after a switch | Replies | Median tok/s | Slowest tok/s | Median ITL | P95 content gap | Median TTFT | Median HTTP completion |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python, 128 tokens | 12 | **22.39** | 21.99 | 44.65 ms | 168.32 ms | 2.163 s | 7.843 s |
| Long branch one, 63 tokens | 12 | **13.48** | 13.25 | 74.18 ms | 163.78 ms | 3.344 s | 7.954 s |
| Long branch two, 44 tokens | 12 | **12.98** | 12.83 | 77.07 ms | 162.88 ms | 3.311 s | 6.633 s |

The [previous warm long-only service](../measurements/continuation/live/confirm.jsonl) had medians of 13.04 and 12.55 tokens/s on trials 2–4. The corresponding P95 gaps were 168.98 and 168.03 ms. Here, both long decode rates improved, and both tail gaps fell. First-text medians changed by about +17 and −34 ms respectively. This is an empirical check on the recorded continuations. It cannot establish a guarantee for arbitrary traffic. Median slot restore time was 0.584 s. The median time from starting a restore to seeing L1 text was 3.926 s.

```bash
python3 analysis/adaptive_report.py --pair staged-code staged-long
```

### What it cost to get there

The first [code-first request](../measurements/adaptive/staged-code/begin.jsonl) read 57.45 GB and ran at 4.70 tok/s. The first [coding request after long-only warm-up](../measurements/adaptive/staged-long/work.jsonl) read 39.61 GB and ran at 5.98 tok/s. Joint placement took 10.40 s in the former process and 11.82 s in the latter. This work is synchronous. The affected requests took 14.11 and 14.50 s to first text. A process restart discards the learned state.

The speed target applies to the interval after first text. Including the prompt, 128 output tokens in a median 7.84 s gives about 16.3 tokens/s end to end. The measured 44.65 ms ITL is a mean gap within a response, aggregated by median across requests. Bursts from speculative verification are visible in the P95 column.

### Does it transfer to a different problem?

The [LRU sequence](../measurements/adaptive/staged-code/lru.jsonl) started with a real change in routing. Its first request ran at 11.26 tok/s. The second reached 23.52. The third paid for the new placement, with 12.03 s to first text. The next three immediate LRU returns after long traffic ran at **29.42, 29.30 and 29.40**. L1 stayed at 13.09–13.50 and L2 at 12.75–13.07. The preceding build had a 6.89 tok/s long return after refitting. Retiring 834 old experts no longer required by either workload removed that large read spike in this sequence.

[Switching straight to a new SQL task](../measurements/adaptive/staged-code/sql.jsonl) exposed a limit of the staged policy. Alternating immediately gave 10.91, 10.26, 27.27 and 28.54 tok/s on SQL. The first long return fell to 7.52 and 7.72. The next L1 carried an 18.80 s first-text delay. The policy waited for two similar observations before changing the bank and had to recover the long task's CPU pages. This failure stays in the report.

## What counts as a return

Use one 48 GiB MTT S4000, a 100 GiB host cgroup, 14 CPU workers, all six DeepSeek V4.1 Flash 1214 Q2_K_S shards and the matching DSpark companion. The server exposes one loopback slot and a 1,048,576-token window. The long measurement is a **cached continuation at 132,227 input tokens**. The allocation alone says nothing about performance at a million tokens.

| Workload | Prompt and generation | Checks on every reply |
|---|---|---|
| C, Python | Merge time intervals. 55 input, 128 output, zero prompt reuse | 128 nonempty content events, 92 of 137 proposals accepted |
| L1, long branch one | 132,227 input, 63 output | 33 of 58 accepted |
| L2, long branch two | 132,227 input, 44 output | 22 of 41 accepted |
| P, Python | LRU cache. 47 input, 128 output, zero prompt reuse | 100 of 104 accepted |
| S, PostgreSQL | Windowed ranking. 54 input, 128 output, zero prompt reuse | 100 of 104 accepted |

For L we restore the same private 132,270-token snapshot once per pair, then replay two archived AgentX request bodies in order. The controlled comparison reuses 132,159 input tokens, leaving 68 new ones in each request. A second separately labelled server setting can reuse 132,223 tokens, leaving just four. This is an HTTP replay of a specific pair from the [existing workload](agent-ttot.md). The timing client is [switch_trials.py](../scripts/switch_trials.py). It does not run the full AgentX benchmark. The verifier checks the payload digest, response digest, input and output counts, cached count, nonempty events and draft acceptance against prior results. Greedy decoding and seed 42 are fixed. Matching digests establish repeatability for these inputs. They do not validate quality on other prompts.

The **code-first** process starts with three C requests and three L pairs. Its measured alternation starts immediately with C. The **long-first** process starts with three L pairs, then four C requests. Its measured alternation starts with L. Neither order inserts a coding warm-up between L2 and the scored C. There is no answer cache. The server learns aggregate routing behavior from completed windows in its own process. The client never tells it which experts to retain.

For each response, decode speed is `(N − 1) / (last text time − first text time)` using seconds. ITL is the same span divided by `N − 1`. We report medians of individual response rates. P95 is the nearest rank over pooled, adjacent nonempty content gaps. A multi-token speculative step can cause bursts even with a good mean ITL. TTFT starts at HTTP send and ends at the first nonempty content event. Completion includes the rest of the HTTP body. We show the explicit slot restore separately, counted once per long pair. The JSON report includes restore-to-first-text and restore-to-final-body durations. The process I/O count is the change in Linux `/proc/<pid>/io` read bytes at client-observed boundaries. It cannot identify the tensor responsible or measure DRAM bandwidth.

## Why the first return was slow

The old [fixed coding result](residency.md) was **21.46 tokens/s** on warm repeats. Alternating workloads stresses an additional resource. A 3,450-entry GPU bank cannot hold all weights touched by both requests. A useful placement also has to leave enough RAM for the complementary CPU weights, the KV state and the draft model. Raising the configured GPU percentage does not move absent weights into VRAM.

| Experiment | What changed | Measured consequence |
|---|---|---|
| [Unchanging admission](../measurements/adaptive/original/swap.jsonl) | Changed draft width and dispatch per workload, kept the original admission rule | 5.14 tok/s median across three immediate returns. The long medians were 9.35 and 7.37. |
| [Joint placement](../measurements/adaptive/placement/swap.jsonl) | Looked at both histories before selecting experts | Coding reached 8.72. Long performance fell. Changing the GPU owners alone was insufficient. |
| [Separate CPU and GPU copies](../measurements/adaptive/partition/swap.jsonl) | Reduced duplicate weight pages and prepared the host complement | Median 20.60. Reversing startup order still produced a slow first return. |
| [Runtime dispatch](../measurements/adaptive/automatic/cross.jsonl) | The server picked the workload profile on its own | Five of six returns passed. The first ran at 18.11, with 701 MB of reads after first text. |
| [Omit duplicate host packs](../measurements/adaptive/lean/cross.jsonl) | Skipped 1.32 GiB normally served by device projections | First return 16.27. The extra space alone did not fix the miss. |
| [Retain the draft](../measurements/adaptive/draft/cross.jsonl) | Kept faulted draft pages in host RAM | First return 20.28, with 84.85 MB read during generation. |
| [Cache embedding rows](../measurements/adaptive/embedding/cross.jsonl) and [skip duplicate hints](../measurements/adaptive/hinted/cross.jsonl) | Served exact weight rows through the original dequantizer and skipped redundant n-gram prefetches | 11.85 MB, then 0.16 MB of generation reads. The latter still ran at 20.42. |
| [Populate CPU mappings](../measurements/adaptive/mapped-code/cross.jsonl) | Prepared the host page tables once per placement change | First return 21.73. The next five were 22.29–22.40. |

These sequential experiments identify likely bottlenecks. They involve separate process starts with shared-host variability and differing entry states. Their differences are not additive speedups. The [mapped long-first repetition](../measurements/adaptive/mapped-long/swap.jsonl) included an 11.54 tok/s long reply that overlapped a build. It stays in the data. The staged pair ran without compilation during its timed requests.

### The missing reads belonged largely to the draft

A separate [instrumented switch](../measurements/adaptive/diagnostic/return1.jsonl) charged 724.94 MB to the server. Comparing [per-file page maps](../measurements/adaptive/diagnostic/page-changes.csv) showed 680.15 MB newly present in DSpark, 36.88 MB in shard six, 7.91 MB in shard five and zero newly present pages in target expert shards two to four. The [tensor breakdown](../measurements/adaptive/diagnostic/tensor-changes.csv) attributed about 671 MB to the draft gate, up and down expert tensors. These are MXFP4 tensors in the BF16-labelled draft file.

The launch profile uses [Linux MLOCK_ONFAULT](https://man7.org/linux/man-pages/man2/mlock.2.html) only for that exact read-only draft mapping, bounded to 8 GiB of address space. The amount actually locked depends on touched pages and host permissions. A zero-byte or failed lock is visible in the log. The target expert files and the 110.6 GB n-gram table are outside this lock. A bounded, process-local row cache holds immutable quantized bytes. It never stores generated text. An unrecognized row falls back to the original file. [Page residency](https://man7.org/linux/man-pages/man2/mincore.2.html) is a snapshot and does not prove that page-table entries are ready. [MADV_POPULATE_READ](https://man7.org/linux/man-pages/man2/madvise.2.html) prepares known CPU mappings explicitly.

### Rebuilding the GPU bank

Each expert entry contains three original 3,870,720-byte projections. The default bank holds 3,450 triplets, about 37.31 GiB of raw weights. The allocator checks the actual free space before admission. In the reference switch, the two observed windows touched 10,547 distinct layer/expert pairs. Of those, 7,151 still needed a CPU copy. The difference from 10,547 minus 3,450 is 54 GPU entries also used by the guarded CPU prefill path.

1. At request start, the server uses four draft positions below 4,096 input tokens and two otherwise. This is an input-length heuristic. It does not classify programming languages. The earlier overlap check still validates any cached attention history before its result is used.
2. The [planner](../experiments/adaptive/balance.cuh) records verified forward-pass routing counts, including speculative candidates. It keeps up to 160 small-step observations per layer in a window. For each available slot it estimates how much moving an expert would shorten the slower of the CPU and GPU portions across the observed steps. Repeated uses can share host work. The short and long scores have weights 55 and 45. The settings are heuristics, not measured hardware constants.
3. The [manager](../experiments/adaptive/adaptive.cuh) preserves matching owners, synchronizes the device stream, and moves only missing projections. It releases whole interior host pages only when the original CPU route no longer needs them. Shared edge pages and tiled CPU prefill are protected. Linux may decline the hints. A missing row always has an exact fallback.
4. One different short request does not justify replacing the bank. A completed window must differ from the learned routing distribution by at least 0.28 in total variation distance. A second window must be within 0.14 of that candidate. A qualified replacement recomputes the joint plan, preserving the other workload's observations.

The [parallel-only run](../measurements/adaptive/parallel/learn.faults.csv) incurred 300,545 major faults before first text on the first request of learning pair two. Reading the [incoming expert projections](../measurements/adaptive/staged-code/learn.faults.csv) ahead of the GPU copy reduced that count to six. Rebuild time was 20.84 versus 10.40 s. TTFT on the affected request was 24.57 versus 14.11 s. All three figures include work paid during learning. The next warmed interval is reported separately.

## Earlier detection of an unfamiliar request

The [staged revision](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/tree/57572985e9a76e15c0b7460e6fe7a34c4c5ed95b/experiments/adaptive) is the exact code behind the two-order results above. To address the SQL regression, the next revision made a decision during prefill, before the two-window replacement rule can fire.

- For a short prefill group of 7–256 tokens, inspect actual selected experts at each layer. If at least four experts and at least 6% of that layer's distinct choices are new, first age host copies specific to the previous short task. Keep every selection in the current prefill and the long profile. This uses available router output only.
- If the short task has changed twice, defer its full profile replacement until the next short request. This explicitly charges the transition to that request's first-text latency.
- Reject a proposed placement above an 80 GiB expert-data budget on the CPU. The check counts full projection triplets including duplication for tiled CPU prefill. The cap reserves space for the draft, other tensors and context on this 100 GiB host. It does not enforce an operating-system memory limit.

In the [first comparison](../measurements/adaptive/protected-code/cross.jsonl) all six coding returns met 21, with a 22.38 median and 21.90 minimum. Replacing the coding profile took 5.99 s on the [LRU task](../measurements/adaptive/protected-code/lru.jsonl). The next long branches ran at 13.17 and 13.11. The [unfamiliar SQL sequence](../measurements/adaptive/protected-code/sql.jsonl) still had a second long return at 6.93 and 7.12. Early retirement did not isolate the long profile fully.

In a [separate 2 GiB RAM-cache control](../measurements/adaptive/cache-control/cross.jsonl), all six coding returns cleared 21. The five L1 requests with 132,223 reused tokens had a 1.04 s median to first text. L1 with 132,159 reused tokens took 3.33 s once. A [new TypeScript task](../measurements/adaptive/cache-control/types.jsonl) started at 7.88 tok/s and reached 26.60 on its fourth appearance. The first long return following that task fell to 10.70 and 12.09. These slow transitions remain in the archive.

## Temporary reservation during a change in routing

In the [code-first](../measurements/adaptive/anchor-code/cross.jsonl) and [long-first](../measurements/adaptive/anchor-long/swap.jsonl) repeats, all 12 learned coding returns exceeded 21 tok/s. The median was 22.41 and the minimum was 22.23. The two long medians were 13.55 and 13.04. The temporary hold was inactive for these already familiar switches.

In the [earlier retirement experiment](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/tree/a74ad87e22c58baab8e3f419aac6359c4e5471a3/experiments/adaptive), the old short-task weights could still compete with weights needed by the long branches. We tried protecting the exact host projection ranges of the long profile for one unfamiliar short request. The device bank stayed at 3,450 entries. A release callback also covers canceled requests. The server checks the time limit at layer zero and releases the hold on finalization, slot release or the next request boundary. A timeout check runs only while forwards are progressing.

In the [SQL challenge](../measurements/adaptive/anchor-code/sql.jsonl), L1 ran at 13.51 and 13.51 tokens/s on its first two returns from SQL. L2 reached 13.14 and 12.96. Both branches recorded zero storage reads during generation. L1 still took 5.00 and 5.33 s to first text. The first two SQL requests ran at 11.36 and 13.85 tokens/s. The third and fourth reached 28.85 and 29.41.

The [memory series](../measurements/adaptive/anchor-code/activity.csv) sampled every 1.5 s shows the process's locked address range increasing from 7.92 GiB to a peak of 65.22 GiB, then returning to 7.92 GiB. The extra 57.30 GiB relates to the target. The permanent part is the draft. All four [release events](../measurements/adaptive/anchor-code/events.txt) reported zero failures. We recorded no cgroup OOM kills. The first LRU request paid 7.76 s to obtain the hold and 4.53 s to release it. The release happened after the last text event, before HTTP completion. A decode-only chart misses both costs. These results motivated a smaller targeted repair.

## Repairing just the missing pages

Across the [code-first](../measurements/adaptive/light-code/cross.jsonl) and [long-first](../measurements/adaptive/light-long/swap.jsonl) runs, the median over 12 learned coding returns was 22.51 tok/s. Every one reached 21. The lowest was 22.14. L1 and L2 held 13.50 and 13.06. The [memory series](../measurements/adaptive/light-code/activity.csv) stayed at the draft-only locked range throughout.

The [temporary hold experiment](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/tree/023b0ce65c0e496228092d24090fff5c37081de3/experiments/adaptive) protected decode but had high first-text and finalization costs on unfamiliar prompts. The next run left the target reservation disabled. The process checks for missing host pages after a short reply if routing has changed substantially. A particularly large shift, at least 0.42 over at least 24 small forward passes, can replace the short profile on the next short request after a single observation. Smaller changes retain the two-observation rule. These thresholds are tuning choices.

The second [LRU request](../measurements/adaptive/light-code/lru.jsonl) reached 29.27 tok/s. The short model had to relearn its expert placement, so TTFT was still 7.90 s. The [SQL request](../measurements/adaptive/light-code/sql.jsonl) spent about 0.12 s after its last text event instead of 4.62 s. Its first long return still fell to 9.17 and 12.46 tok/s. The server had reported zero missing expert pages at dispatch. The check was too narrow to predict memory pressure during the rest of that request.

```bash
python3 analysis/adaptive_report.py --timeline light-code
python3 analysis/adaptive_report.py --timeline anchor-code
```

The timeline keeps the interval after last text separate from generation. It includes all transfer requests, including the first exposures, before aggregating any return rates.
