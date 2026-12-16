# Single-user decode on the S4000, 16 December 2026

**Same DeepSeek V4.1 Flash 1214 Q2_K_S weights, same BF16 DSpark draft, one slot.** A new CPU path and a revised expert split reached 16.35 tokens/s in the last four short replies. The same-day control reached 15.86 tokens/s. The [previous rollout](tensor-release.md) measured 16.27 and 15.84 in two windows, so the difference is small relative to run-to-run variation. The target remains 70 tokens/s, or 14.29 ms per token.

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
