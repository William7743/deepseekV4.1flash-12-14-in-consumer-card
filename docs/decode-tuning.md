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
