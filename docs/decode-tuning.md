# Single-user decode on the S4000, 16 December 2026

[Latest clean build and deployment checks](decode-release.md) · [Rebuild the patches](../experiments/decode/README.md)

[DSpark proposal limits and muPTI captures 7–9](decode-proposals.md)

## Initial CPU panel

**Same DeepSeek V4.1 Flash 1214 Q2_K_S weights, same BF16 DSpark draft, one slot.** A new CPU path and a revised expert split reached 16.35 tokens/s in the last four short replies. The same-day control reached 15.86 tokens/s. The [previous rollout](tensor-release.md) measured 16.27 and 15.84 in two windows, so the difference is small relative to run-to-run variation. The target remains 70 tokens/s, or 14.29 ms per token.

[Follow the subsequent CPU and GPU timeline investigation](../experiments/mupti/README.md) and [inspect the per-graph records](../measurements/mupti/).

## What the client received

The [short client](../scripts/bench.py) alternates two 34-token questions and requests 32 tokens. The [coding client](../scripts/extended.py) requests 128 tokens after 55 input tokens. Both use temperature zero, no prompt reuse and a maximum of two proposed tokens per step. Each row below uses the same number of replies per configuration. The server process read zero bytes from storage in these windows.

| Probe and window | Configuration | Median TTFT | Median TPOT | P95 event gap | Median tokens/s |
|---|---|---:|---:|---:|---:|
| Short, last 4 | Reference | 2.98 s | 63.21 ms | 148.01 ms | 15.86 |
| Short, last 4 | CPU panel | 2.72 s | 61.31 ms | 142.02 ms | 16.35 |
| Coding, last 2 | Reference | 3.54 s | 68.36 ms | 180.05 ms | 14.63 |
| Coding, last 2 | CPU panel | 3.52 s | 63.66 ms | 167.92 ms | 15.71 |

We timed first content to last content and divided by the number of generated tokens minus one. Speed is the median of the individual reciprocal times. P95 pools the streaming gaps, including bursts of accepted tokens. The 30 measured replies match the earlier reference text hashes. This covers these prompts only.

**Starting state matters.** The reference was already warm on the short questions. The candidate started a fresh process, read 21.45 GB over 14 short replies and reached 15.55 tokens/s across all 14. The reference reached 15.77 across all eight. When switching to the coding question, the first decode read 24.78 GB and 25.24 GB respectively. Speed was 4.36 and 4.43 tokens/s. Repeating a question with no prefix reuse can still warm the weight pages.

## Changes and checks

1. The CPU packs each pair of 32-byte Q8_K activation slices into a contiguous 64-byte vector before the Q2_K loop. The same vector serves many output rows. In the three-position microbenchmarks the 5120-wide path took 762 µs versus 922 µs, the 2304-wide path 715 µs versus 920 µs. All 1–6 position comparisons against the reference dot produced zero mismatches.
2. A common queue distributes only the selected CPU rows and can run gate and up together when the GPU has both weights. The GPU assignment target also changed from 67% to 72%. These service measurements combine the changes. The first candidate routed the second result to the wrong output buffer. It failed the first text comparison, was stopped, corrected and excluded. All reported panel trials use the corrected path.
3. Pinning the 14 workers across two sockets gave 12.77 tokens/s for the coding reply. Allowing the scheduler to place them on the socket holding the weight pages gave 16.05 and 15.82. We kept the original CPU set. See [the placement sweep](../measurements/decode/affinity.csv). Local and wide pin within that socket, near moves the lead thread closer to the GPU, other moves the whole team and inter alternates sockets.
4. Each 3,870,720-byte expert matrix occupies 945 aligned 4 KiB pages. A single read-ahead hint made 768 pages resident after 5 ms on this host. Splitting the same region into chunks of 512 pages or fewer covered 945 of 945. Each size used eight distinct, initially cold regions. This is a Linux page-residency probe. A change in resident pages alone does not measure a change in token speed.

## Reproduce the calculations

Run `python3 analysis/decode_tuning.py` from the repository root. It checks the per-request counts, cache use, timestamps and output digests against the earlier release, then prints all-request and tail statistics. The [raw records](../measurements/decode/) include both warm-up and measured requests. No model download is needed for the offline check.

## Which changes carried over to complete replies?

The combined path won all eight short comparisons and all four coding comparisons in a single process. The CPU queue helped more on the code than on the short prompts. Adding segmented page hints changed the warm medians by less than 0.04 tokens/s. Most of the short-prompt gain came from sharing key and value loads between four attention heads.

| Changes enabled in order | Short TPOT | Short tokens/s | Short P95 gap | Coding TPOT | Coding tokens/s | Coding P95 gap |
|---|---:|---:|---:|---:|---:|---:|
| 0 · original paths | 62.66 ms | 16.03 | 143.71 ms | 69.05 ms | 14.48 | 183.29 ms |
| 1 · CPU panel and common queue | 62.87 ms | 15.95 | 144.91 ms | 65.82 ms | 15.19 | 173.80 ms |
| 3 · also balance and split page hints | 62.73 ms | 15.99 | 144.72 ms | 65.74 ms | 15.21 | 173.16 ms |
| 7 · also share attention loads | **60.92 ms** | **16.46** | **140.67 ms** | **62.27 ms** | **16.06** | **162.57 ms** |

Each row summarizes eight short replies and four coding replies. For the short prompts separately, X went from 14.87 to 15.37 and Y from 17.07 to 17.77 tokens/s. Median within-block TPOT fell by 2.15 ms on the short replies and 7.06 ms on the coding replies. Median paired differences can differ from the difference of medians.

The CPU worker count stayed at 14 and the GPU assignment target stayed at 67% throughout this run. All four settings used the original GPU libraries, one resident weight cache and the same diagnostic switch at graph boundaries. We alternated X and Y once per round for 20 rounds and sent the coding question once per round for 19 rounds. We set aside the first four short rounds and three coding rounds for cache warm-up and numerical checks. The four measured blocks followed the orders 0/1/3/7, 7/3/1/0, 3/7/0/1 and 1/0/7/3. Every setting ran once in each position. Prompts and the order of the two workloads were fixed.

All 59 replies including warm-ups matched the archived lengths, output digests, proposal counts and acceptances. In mode 11 the attention code also ran alongside the original kernel and compared each output element. The original result continued through the model. The comparison logged no unequal elements. The new code applies only when F16 keys and values share the same storage and meet the tested shape and mask conditions. It keeps the FP32 dot-product reduction and online softmax order.

The measured control and full path had zero process reads. One coding request in mode 1 read 446,464 bytes. The first coding warm-up in mode 11 read 22.46 GB during decode and reached 4.43 tokens/s. The warm experiment leaves cold-request performance unresolved.

Run `python3 analysis/decode_matched.py` to check [all short and coding requests](../measurements/decode/matched/) and recompute the statistics. Event times are seconds relative to request start, rounded to eight decimal places. The controls are specific to this build and hardware.

## A conversation with a restored prefix

We replayed five saved states from the [single-user KV experiment](kv-placement.md). The slot was cleared and restored before **each** request. The engine reused all but the last eight input tokens and generated 32 fresh tokens. We checked the hash of the complete request, prefix length, number of output events, proposal count, acceptances and answer hash against the existing host-KV records. Neither prompts nor snapshots are in this repository.

### The first attention implementation

| Total input | Prefix reused | Original TPOT | Mode 7 TPOT | Original tokens/s | Mode 7 tokens/s | Change in speed |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 120 | 74.63 ms | 67.93 ms | 13.40 | 14.72 | +9.9% |
| 512 | 504 | 87.29 ms | 75.06 ms | 11.46 | 13.32 | +16.3% |
| 2,048 | 2,040 | 93.06 ms | 78.74 ms | 10.75 | 12.70 | +18.2% |
| 4,096 | 4,088 | 104.47 ms | 89.07 ms | 9.57 | 11.23 | +17.3% |
| 8,192 | 8,184 | 95.04 ms | 80.96 ms | 10.52 | 12.35 | +17.4% |

The first two requests at each length warmed the pages and checked the four-head kernel against the reference. The next eight ran in order 0/7/7/0/7/0/0/7. All 40 measured requests had zero process reads and all 50 matched the archived replies. Mode 7 was faster in all 20 adjacent pairs. The 8,192-token reply accepted 18 of 26 draft tokens and the 4,096-token reply accepted 16 of 29. Comparisons across lengths also change the prompt and output.

A separate trace of the last 13 verification steps at 8,192 tokens attributed 38.78 ms per step to attention and 12.19 ms to the lightning indexer. The whole target pass took 171.39 ms per step. These internal timings include instrumentation and exclude the draft.

### The next change at 8,192 tokens

We started a new process on the 8,192-token case. The expert cache filled in a different order and mode 7 itself rose from 12.35 to 13.32 tokens/s. The useful comparison here is within the new process.

| Enabled paths | Median TPOT | Median tokens/s | P95 gap |
|---|---:|---:|---:|
| 7 · four heads share K/V loads | 75.10 ms | 13.32 | 181.58 ms |
| 23 · two heads, four positions per update | 72.42 ms | 13.81 | 176.32 ms |
| 55 · also group four index keys | 68.31 ms | 14.64 | 165.73 ms |
| 119 · also vectorize the ungated residual mix | 68.30 ms | 14.64 | 165.34 ms |

The two-head code keeps the FP32 accumulator in registers while processing four successive positions. When the running maximum changes, it applies the same rescaling in the original order. The indexer converts each group of four keys once for all query positions. It retains the FP32 reduction order and the original head weights. The last change alone had no clear effect here.

The first four requests covered numerical comparisons and warm-up. The next sixteen rotated the four configurations, four observations each. The first request read 13.27 GB after the first token. The measured requests read zero bytes. All 20 requests matched, including draft counts. The trace and the five-level trial used the same slot settings and unchanged weight files. A configured million-token context has not been validated at that length.

Run `python3 analysis/decode_prefix.py` to validate the [five lengths](../measurements/decode/matched/prefix.jsonl) and [8,192-token follow-up](../measurements/decode/matched/kernels.jsonl) against the [saved host records](../measurements/kv/confirm.jsonl).

## Client validation after the Moore Threads traces

The [muPTI investigation](../experiments/mupti/README.md) identified avoidable work in small index projections and in preparing the attention window. In the second diagnostic process, after disabling capture and discarding the drain pair, we rotated the following four paths within each workload. The original and full paths both recorded zero process reads in the measured windows.

| Mode | Enabled changes | Short TPOT | Short tokens/s | Short P95 gap | Coding TPOT | Coding tokens/s | Coding P95 gap |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Original | 63.40 ms | 15.81 | 146.98 ms | 68.77 ms | 14.54 | 182.31 ms |
| 119 | CPU experts, two-head attention, grouped indexer, residual mixing | 59.58 ms | 16.85 | 137.59 ms | 60.23 ms | 16.60 | 157.37 ms |
| 375 | Also run the small index projection on the CPU | 58.90 ms | 17.02 | 135.88 ms | 59.76 ms | 16.73 | 156.25 ms |
| 503 | Also split attention row movement across workers | **56.64 ms** | **17.71** | **130.22 ms** | **57.73 ms** | **17.32** | **151.47 ms** |

Each row uses eight short replies and four coding replies. The order within each block was 0/119/375/503, 503/375/119/0, 375/503/0/119 and 119/0/503/375. The full path improved median speed by 12.0% on the short questions and 19.1% on the coding question. Median time to first token changed from 2.84 to 2.50 seconds on the short questions and 3.55 to 3.53 seconds on the code. All 70 replies including the diagnostic and warm-up ones matched their archived digests and draft counts. One coding request in mode 375 read 368,640 bytes in the measured window.

The [complete stream records](../measurements/decode/followup/client.jsonl) flag the 48 measured replies, six warm-up pairs, two captured pairs, the drain pair and four coding warm-ups. Mode 511 repeats the calculation with numerical comparisons enabled. The very first short pair also tested early page hints. The first coding warm-up read 22.46 GB in decode and reached 4.34 tokens/s. That run included numerical checks, so it cannot isolate the cost of cold storage. No prompt was reused.

We also swept [GPU placement](../measurements/decode/followup/placement.csv) using the same X/Y pair in forward and reverse order. Each pair is represented by its two raw client durations from the first to last content token. Query targets of 45%, 53% and 60% gave median pair-mean TPOT near 59 ms. Expert targets of 61% and 67% were also close, while 89% took over 61 ms. We kept the original 60% and 67% settings. Run `python3 analysis/decode_followup.py` to verify the request order, counts, outputs and placement sweep.

## Cold experts and warm GPU submissions

[Two more muPTI captures](../experiments/mupti/README.md#why-the-first-coding-reply-took-longer) show very different costs even with identical replies. After switching from X/Y to the coding prompt, the server read 26.28 GB in decode. The next captured reply read zero. The mean routed gate/up and down spans together fell from 355.55 to 44.21 ms per three-position target graph, while device activity remained near 31 ms. The expert cache was full. A warm GPU launch optimization cannot remove the first request's storage cost.

We then tested MUSA Graph replay on fixed, device-resident projections, keeping the expert routing and accumulation order unchanged. The original kernels still read newly packed activations on each call. All tests below use the mode 503 CPU path and the same 60% query and 67% expert targets.

| Untraced client measure | Direct submission | Graph replay |
|---|---:|---:|
| Median of X/Y pair mean TPOT | 57.03 ms (6 pairs) | 55.76 ms (4 pairs) |
| Coding median TPOT | 57.57 ms | 56.72 ms |
| Coding median speed | 17.37 tokens/s | 17.63 tokens/s |
| Coding P95 gap | 150.35 ms | 148.30 ms |

The [short sweep](../measurements/decode/followup/graphs.csv) starts with four warm-up pairs. The next 24 pairs test no graph (0), linked A → B only (1), standalone dense projections only (2), shared projection only (4), all three (7), then changes in the expert thread block. Modes 8, 16 and 24 use 64, 256 and 512 threads, each tested twice. All were slower than the original 128. Individual graph subsets yielded 56.68, 56.85 and 57.43 ms respectively. These small sweeps guided selection.

The [coding confirmation](../measurements/decode/followup/graph-code.jsonl) uses six adjacent pairs with order reversed on alternate pairs. All three graph paths together won each pair. Neither arm read from storage in those twelve requests. All 56 short and 16 coding replies including the captures matched their reference output hashes and draft counts. Use `python3 analysis/decode_graphs.py` for the audit. TPOT uses the individual event times and medians before rounding.

### Reverse-order prefix control

We also repeated the [restored-prefix comparison](../measurements/decode/matched/prefix-retest.jsonl), this time starting at 8,192 tokens and descending. Each level has two setup replies, then four requests per arm, with zero storage reads in the measured windows. The 50 replies matched the original request digests, text hashes, cached counts and proposals. Mode 119 predates the last two CPU changes and graph replay.

| Total input tokens | 8,192 | 4,096 | 2,048 | 512 | 128 |
|---|---:|---:|---:|---:|---:|
| Original, tokens/s | 11.04 | 9.95 | 11.03 | 11.81 | 13.60 |
| Mode 119, tokens/s | 14.73 | 12.85 | 14.12 | 14.61 | 15.56 |

Run `python3 analysis/decode_prefix.py` to check all three series. Eight prompt tokens are new at each level. Snapshot restore precedes the request and is outside the timer. These cases do not measure full prefill or one-million-token decode.

## Follow-ups after the first clean build

We kept the [verified package](decode-release.md) as the control. Two diagnostic builds allowed changes at graph boundaries. All 160 replies, including warm-up and instrumented windows, matched the archived text hashes, counts, zero prompt reuse and draft counters. No variant in these two screens was promoted. Our objective is a repeatable reduction in the time the client waits for output.

### CPU dots and thread synchronization

We tried multiplying the unpacked Q2 codes by their four-bit scales before a byte dot. A product is at most 45 and fits within each byte of a 16-bit product. We kept the eight FP32 partial sums. We also tested a synchronization point where each worker signals its own padded flag and the lead worker advances a common generation. This avoids a shared increment but busy-waits if a worker is descheduled.

| CPU variant | X/Y tokens/s | X/Y wins vs control | Coding tokens/s | Coding wins vs control |
|---|---:|---:|---:|---:|
| 0 · verified path | 18.12 | — | 17.57 | — |
| 1 · byte dots and loop tuning | 17.96 | 2/8 | 17.65 | 2/4 |
| 2 · worker flags | 18.15 | 3/8 | 17.71 | 4/4 |
| 3 · both | 17.94 | 6/8 | 17.70 | 4/4 |

Each comparison matches the same prompt and block. All measured requests had zero reads. Worker flags reduced median paired coding TPOT by 0.43 ms, but did not win a majority of short comparisons. Each entry in [the 64-request log](../measurements/decode/sweeps/workers.csv) contains the first-to-last content duration, first-content delay, bytes read, output digest and counters.

### Device writes, staging and checking resident pages

In [the projection microbenchmark](../measurements/decode/sweeps/projection-input.csv) we tested three changes in combination. Bit 1 coalesces writes at the end of the legacy reduction. Bit 2 copies the original Q8 activation blocks in bulk to mapped memory and separates the bytes and scales on the device. Bit 4 polls the stream before falling back to a blocking wait. Two runs in opposite order yielded 458.54 µs for the three-position control and 446.78 µs for bulk input alone. Polling alone gave 462.22 µs.

For the [expert kernel](../measurements/decode/sweeps/expert-writes.csv), mode 0 issues the original stores, 1 uses a shared output tile, 2 gathers the results with four subgroup shuffles and 3 uses one shuffle after choosing a register. All variants wrote to mapped host output. Mode 2 reduced the two-run average of the medians from 160.78 to 149.95 µs for 12 down routes. For 18 gate/up routes it increased from 238.55 to 243.12 µs. We tested the gather on down only in the service. Across both microbenchmarks all 10,569,728 numerical comparisons matched.

| Live variant in [the 96-request log](../measurements/decode/sweeps/staging.csv) | X/Y tokens/s | X/Y wins | Coding tokens/s | Coding wins |
|---|---:|---:|---:|---:|
| 0 · verified path | 17.95 | — | 17.54 | — |
| 1 · grouped down stores | 17.98 | 5/8 | 17.55 | 3/4 |
| 2 · bulk activation input | 17.99 | 4/8 | 17.59 | 2/4 |
| 3 · both device changes | 18.09 | 4/8 | 17.57 | 4/4 |
| 7 · also skip recent CPU page checks | 17.98 | 4/8 | 17.59 | 3/4 |
| 15 · also skip recent GPU assignment checks | 18.09 | 4/8 | 17.58 | 2/4 |

Here "recent" means that the pages passed a residency check in approximately the previous 1.5 seconds. Skipping the check cannot change the required weights. It risks a page fault if the OS has since reclaimed them. One coding request in mode 15 read 577,536 bytes during decode. The other measured requests had no reads. The paired TPOT changes with both device changes were +0.05 ms on the short questions and −0.13 ms on code. A change in the median of a mixed X/Y sample can look larger than the typical within-prompt difference.

Four setup pairs timed the [page checks](../measurements/decode/sweeps/residency-work.csv) separately. Each pair spans 34 target graphs including prompt processing. Modes 16 and 31 add counters to modes 0 and 15. Checks in the GPU assignment routine went from 9,318 calls per pair to 4,890 and 4,872. Their measured total fell from about 35 ms to 19 ms. The CPU hint counters sum time across workers and must not be added to the elapsed request time. Savings on a subroutine can be hidden by concurrent work.

Run `python3 analysis/decode_sweeps.py` from the root to reproduce the paired comparisons. For the 64-request study, six short pairs and four code requests precede the two measured blocks of work. For the 96-request study, ten short pairs and four code requests precede the measured work. In each workload, four rounds of all variants permute the order. The audit checks the exact sequences and retains the excluded warm-up and instrumented samples.
