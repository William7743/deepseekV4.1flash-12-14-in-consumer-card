# Returning to code after a 132K conversation on one S4000

**12 of 12 first replies back on the learned Python workload cleared 21 decode tokens/s.** Median **22.49**, minimum **21.92**, maximum **22.59**. The two long branches reached **13.54** and **13.08 tokens/s**. The long-first server's very first encounter with that question ran at **6.44**. New tasks can select different experts and trigger gigabytes of storage reads.

[Reproduce the run](../experiments/adaptive/README.md) · [Verify every phase](../analysis/adaptive_report.py) · [Read the data](../measurements/adaptive/README.md)

## Selected build

These figures pool six alternating returns in each of two independent server starts. The coding medians were 22.48 for [code first](../measurements/adaptive/reserve-code/cross.jsonl) and 22.49 for [long first](../measurements/adaptive/reserve-long/swap.jsonl). We switched directly from the second long branch to a new, uncached coding request. Both starts recorded zero server storage reads across the 36 scored HTTP calls. Slot reads are measured separately. The planner had previously observed both workloads. Neither timing window overlapped a build.

| Reply | Count | Median tok/s | Slowest tok/s | Median ITL | P95 content gap | Median TTFT | Median HTTP completion |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python, 128 tokens | 12 | **22.49** | 21.92 | 44.47 ms | 167.69 ms | 2.136 s | 7.783 s |
| Long branch one, 63 tokens | 12 | **13.54** | 13.36 | 73.86 ms | 162.93 ms | 3.312 s | 7.883 s |
| Long branch two, 44 tokens | 12 | **13.08** | 12.97 | 76.46 ms | 162.23 ms | 3.269 s | 6.564 s |

The [previous warm long-only service](../measurements/continuation/live/confirm.jsonl) had medians of 13.04 and 12.55 tokens/s on trials 2–4. Under the same input, cache and output conditions, the new long medians were 3.8% and 4.2% higher. First text arrived about 14 and 76 ms earlier. The previous P95 gaps of 168.98 and 168.03 ms also fell. The historical reference has three pairs. This is an observed comparison on one shared host, without a statistical guarantee on other conversations.

Restoring the private long session took a median 0.574 s per pair. Time from beginning restore to first L1 text was 3.881 s. The 21-token/s criterion applies to the interval after first text. Including prompt work, 128 tokens in 7.78 s gives about 16.4 tokens/s end to end. Speculative verification can deliver several tokens together. The P95 content gap captures those visible pauses.

```bash
python3 analysis/adaptive_report.py --pair reserve-code reserve-long
python3 analysis/adaptive_report.py --timeline reserve-code
python3 analysis/adaptive_report.py --timeline reserve-long
```

### Cold starts and changes of task

| Situation | First exposure | Subsequent response | Cost the decode rate omits |
|---|---:|---:|---|
| [Python, process starts on code](../measurements/adaptive/reserve-code/begin.jsonl) | 5.03 tok/s | 18.47, then 22.56 | First request read 54.72 GB |
| [Python, long workload first](../measurements/adaptive/reserve-long/work.jsonl) | 6.44 | 22.26 | First request read 38.05 GB. The second took 11.13 s to first text. |
| [New Python LRU task](../measurements/adaptive/reserve-code/lru.jsonl) | 12.00 | 29.38 | The second took 8.94 s to first text. The following three returns from long traffic ran at 29.58, 29.61 and 29.54. |
| [New SQL task alternating with L](../measurements/adaptive/reserve-code/sql.jsonl) | 10.09 | 29.25 | First return took 8.93 s to first text. The next two returns both ran at 29.51, with 2.10 and 2.05 s to first text. |

The initial joint placement took 8.62 s and 8.77 s in the [code-first](../measurements/adaptive/reserve-code/events.txt) and [long-first](../measurements/adaptive/reserve-long/events.txt) processes. All such work is included in the corresponding learning requests. Restarting the process discards its learned state. The short workload still needs prior observations to meet the target reliably.

## Keeping enough host space to switch back

The [expert-only repair](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/tree/0bbfd0cc55a1fab1717b7067b1e7d360cb2e99f3/experiments/adaptive) missed demand from the dense weights and the memory needed by the next restore. There are three parts to the change.

1. Record which pages in the last target shard were already present at the first joint placement. This shard includes dense projections and other weights. The scan records presence bits, never tensor values. Matching is limited to the 1214 six-part Q2_K_S layout.
2. On a large routing change, measure the missing pages of the long profile's CPU experts and previously resident pages of the last shard. Compute the gap to 4.5 GiB of spare room under this host's cgroup high threshold. Reclaim cold short-only pages first, starting with those that had no decode visits. This is an eviction target for the kernel, with no change to the container's memory limits.
3. Issue bounded parallel reads and prepare host mappings before finalizing that unfamiliar response. A significant profile change can install the next bank when the next short task arrives. The expensive target lock stays off. The draft setting stays on. A stable familiar return needs neither a new bank nor this extra finishing pass.

The [SQL transition](../measurements/adaptive/reserve-code/sql.jsonl) found 100,474 missing projection pages and 509,128 missing pages in the last shard. At 4 KiB per page these are 0.41 and 2.09 GB. The [server counters](../measurements/adaptive/reserve-code/events.txt) recorded 656 short-only entries selected for reclamation and 1.302 seconds in recovery. The next two long replies ran at 13.36 and 12.90 tok/s. TTFT was 3.55 and 3.35 seconds. Neither long response read additional bytes from storage. This was one transition into a particular SQL task. It is not a guarantee for a stream of unrelated requests.

The assignment order still matters. The [first LRU request](../measurements/adaptive/reserve-code/lru.jsonl) ran at 12.00 tok/s and its second at 29.38. The first SQL request ran at 10.09, followed by 29.25 on the next return from the long context. That return took 8.93 seconds to first text because it installed the replacement profile. The next SQL request started in 2.10 seconds. A fast decode can coexist with a visible startup or finalization delay.

## With the 2 GiB prompt cache enabled

On the same six overlays, in a [fresh service-style process](../measurements/adaptive/service-cache/cross.jsonl), all six coding returns reached 21.89–22.57 tok/s, median **22.45**. L1 had one reply with 132,159 reused tokens and five with 132,223. The latter took a median 1.00 s to first text. All six L2 replies reused 132,223. Keep the four-token and 68-token prompt deltas separate.

We then [interleaved an unfamiliar TypeScript binary-search task](../measurements/adaptive/service-cache/types.jsonl). Its 47-token prompt had 128 output tokens, no prompt reuse and 97 of 116 draft tokens accepted. The first exposure ran at **7.71 tok/s**. The three later returns ran at **25.83, 26.25 and 26.80**. Their time to first text was 11.03, 2.34 and 2.06 s. The first long pair after this new question ran at 12.43 and 12.55, below the preceding familiar medians, with zero generation reads. The [earlier RAM-cache control](../measurements/adaptive/cache-control/types.jsonl) had reached 10.70 and 12.09 on that first pair.

The [monitored locked range](../measurements/adaptive/service-cache/activity.csv) stayed at the draft-only level. The temporary target lock is disabled. No cgroup OOM kills were observed. This check covers one fixed model process on this device. Other prompts, longer active histories, and host contention can change the working set.

### Installed endpoint

We verified the six loaded overlays and repeated the sequence on the installed endpoint with the 2 GiB cache. The [three immediate coding returns](../measurements/adaptive/live/cross.jsonl) ran at **22.01, 22.42 and 22.34 tok/s**. L1 ranged from 13.45 to 13.48 and L2 from 12.92 to 13.03. One long reply reused 132,159 tokens and the other five reused 132,223. All 18 responses including setup matched their reference signatures. We restored the original 132,270-token session after the checks, saved it again, and compared the two 457,320,868-byte files byte for byte. The private session files are excluded from the repository.

```bash
python3 analysis/adaptive_report.py --timeline live
```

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

## Why we went further

An [earlier staged version](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/blob/57572985e9a76e15c0b7460e6fe7a34c4c5ed95b/docs/adaptive.md) passed all 12 learned Python returns at a median 22.39 tok/s. Switching alternately between a fresh SQL task and L exposed a failure. The first two SQL requests ran at 10.91 and 10.26 tok/s. The intervening [long replies](../measurements/adaptive/staged-code/sql.jsonl) dropped to 7.52 and 7.72. A repeated question alone would have missed this regression. The experiments below keep those costs and the unsuccessful variants visible.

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
4. To change one side, measure total variation distance between its prior and recent routing distributions. At 0.28 or more, require a second window within 0.14 of the candidate. For a short prompt with at least 24 small forwards, a shift of 0.42 or more can qualify in one observation. A replacement recomputes the joint plan, retaining the other side’s observations.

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
