# Deployment check on the MTT S4000

We kept DeepSeek V4.1 Flash 1214 Q2_K_S, its six shards and the BF16 DSpark draft. The candidate was installed alongside the previous `97a6cce` release. It uses the same server, output head, one loopback slot, two greedy proposals, 14 CPU workers, host KV, 3,450 GPU expert slots, a 67% assignment target, a 60% query split and 80% Engram rows. The context limit remains 1,048,576. We exercised inputs up to 8,192 tokens.

## Fresh process and workload changes

The [first clean build](../measurements/decode/cert1/) passed all 51 client checks. The two loaded libraries came from the new installation. No activity recorder was loaded. The server was started with the existing adaptive checkpoint setting. The short and coding probes disable prompt reuse.

| Workload in execution order | Median TTFT | Median TPOT | Median tokens/s | Gap P95 | Process reads |
|---|---:|---:|---:|---:|---:|
| X/Y, all 10 | 3.06 s | 58.59 ms | 17.07 | 567.11 ms | 45.43 GB |
| X/Y, last 4 | 3.04 s | 55.36 ms | **18.11** | 128.48 ms | 0 |
| Coding, all 6 | 3.51 s | 57.37 ms | 17.43 | 392.34 ms | 30.81 GB |
| Coding, last 4 | 3.49 s | 57.30 ms | **17.45** | 149.23 ms | 0 |
| Return to X/Y, all 12 | 3.07 s | 62.69 ms | 15.95 | 174.66 ms | 9.31 GB |
| Return to X/Y, last 4 | 2.77 s | 59.18 ms | **16.96** | 137.53 ms | 0 |

The first two short replies reached 3.30 and 4.39 tokens/s. The first coding reply read 25.19 GB during decode and reached 4.54 tokens/s. We then ran three held-out tasks and twenty restored-prefix requests before returning to the short prompts. The first return reached 9.83 tokens/s. Even the final zero-read window was slower than the first warm X/Y window. Treat 18.11 as a four-reply result. The [same-day short control](decode-tuning.md) reached 15.86, and the previous deployment reached 16.27 and 15.84 in [two earlier windows](tensor-release.md). These separate processes had different resident sets.

A request's TPOT is the time from its first to last nonempty content event divided by its output count minus one. Each event must correspond to one token in these probes. We report median speed across replies and nearest-rank P95 across the individual gaps. Draft acceptance creates bursts. Storage is the sum of process read bytes across the stated requests, including prefill. For an interleaved control, see [the client measurements after disabling muPTI](decode-tuning.md).

## Prefixes and output checks

We restored each saved state four times, then provided eight new tokens and requested 32 output tokens. The final three replies at each length read zero bytes from storage. The client timer excludes slot restoration. The first reply at each length is retained in the dataset.

| Input tokens | 128 | 512 | 2,048 | 4,096 | 8,192 |
|---|---:|---:|---:|---:|---:|
| Median TPOT, ms | 62.84 | 67.54 | 69.36 | 76.32 | 67.44 |
| Median tokens/s | 15.91 | 14.81 | 14.42 | 13.10 | 14.83 |
| Accepted / proposed | 17/28 | 17/25 | 17/26 | 16/29 | 18/26 |

Each length has a different request. Draft acceptance and placement also affect the timing. All 28 uncached streams matched the historical output hashes, lengths and proposal counters. All 20 restored replies also matched the original input digests and cache lengths. Arithmetic, code and JSON [held-out results](../measurements/decode/cert1/heldout.jsonl) matched the archived hashes. The synthetic CPU and linked projection checks compared 370,944 output values with zero mismatches. This describes the tested cases only.

Run `python3 analysis/decode_release.py` and `python3 -m unittest discover -s analysis` from the repository root for offline verification. [Build instructions and patch scopes](../experiments/decode/README.md) cover independent reproduction. The unchanged model still falls short of 70 tokens/s (14.29 ms/token).
