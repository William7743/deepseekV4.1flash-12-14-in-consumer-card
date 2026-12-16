# Sharing S4000 memory between expert weights and KV rows

**Single user, one MTT S4000, DeepSeek V4.1 Flash 1214 Q2_K_S.** For the last three turns of a five-turn code review, median streaming ITL fell by **3.3–3.5%** when a GPU cache for attention keys borrowed expert space. At 128 tokens the same arrangement was 3.3% slower. At 512 tokens the difference was below one millisecond.

A third condition in the same process kept all expert slots and used spare GPU memory for the KV copy. It came within 0.48–1.35 ms of the shared pool at 2K through 8K. The larger change came with GPU attention scoring and overlap. The measurements provide little reason to evict experts while memory is free.

**Decision.** Keep the verified `tensor-engram` launch profile as the ordinary service. Treat the optional implementation as a one-slot experiment. With a longer conversation, try spare memory first. If the device cannot spare the working space, sharing a few expert slots is worth testing. We have not established a universal switching length or performed a million-token test.

![Median streaming gap for CPU, spare VRAM and expert-backed KV, plus change relative to CPU](S4000-kv-compare.png)

## What changed

The existing engine stores the authoritative KV state in host memory. This experiment adds a **GPU mirror of selected shared key/value rows**. The host still updates the full cache and supports snapshot restore. During a three-position verification step, the GPU calculates query–key dot products for 48 of 64 heads. The CPU calculates the other 16 heads while that work is in flight. Softmax and value accumulation remain on the CPU. Prompt processing and unsupported layouts follow the original path.

The model selects subsets of compressed history and also uses a 128-token sliding window. One query in these captures used at most 640 KV rows. Consequently an 8K input does not require reading 8K keys per head at every step. The 48-head split applies to computing scores. Because the model shares KV data, the split does not reserve 48 separate copies of the keys.

Each GPU cache page holds 64 rows of 1,024 bytes. The expert and cache allocations grow from opposite ends of the same preallocated region. One complete expert triplet occupies 11,612,160 bytes. The controller retires only whole triplets and clears the displaced slots' residency records before reusing the address range. Original weights remain mapped on the host. GPU copies and work using that pool are ordered on the same stream.

All three in-process modes reserve the same underlying device memory, including an extra 32 triplet equivalents for the spare control. This makes the amount a process monitor shows roughly constant. The controlled variable is **who is allowed to use those bytes**. Changing back to host mode restores the original capacity. The experiment retains its high-water allocation during growth and releases it on reset or a policy switch. An active cache does not automatically shrink after every short request.

## Confirmation measurements

Each cell has four 32-token replies. ITL is the time between the first and final visible events divided by 31, then the median across the four replies. Lower is better. P95 pools all 124 intervals per cell and uses nearest rank. The server reported 32 output tokens and the client saw 32 nonempty text deltas each time. Speculative decoding can still deliver them in bursts.

| Input tokens | CPU scores | GPU, spare | GPU, shared | Shared vs CPU | CPU P95 → shared P95 |
|---:|---:|---:|---:|---|---:|
| 128 | 70.21 ms | 72.36 ms | 72.52 ms | 3.28% slower | 159.91 → 164.28 ms |
| 512 | 77.15 ms | 76.87 ms | 76.47 ms | 0.89% lower ITL | 182.89 → 180.05 ms |
| 2,048 | 83.12 ms | 80.97 ms | 80.24 ms | 3.46% lower ITL | 192.75 → 186.32 ms |
| 4,096 | 92.63 ms | 90.86 ms | 89.51 ms | 3.36% lower ITL | 199.34 → 193.09 ms |
| 8,192 | 83.18 ms | 80.92 ms | 80.44 ms | 3.30% lower ITL | 212.95 → 202.69 ms |

At 8,192 tokens, median decode speed went from 12.02 to 12.43 tokens/s, and the spare control measured 12.36 tokens/s. Spare memory had a lower P95 of 199.44 ms. Shared VRAM won all twelve comparisons against the CPU at the three longest inputs. It beat the spare control in nine of those twelve. These are correlated repeats of the same five turns. They are descriptive results for this workload.

[Confirmation records](../measurements/kv/confirm.jsonl) · [GPU head sweep](../measurements/kv/grid.jsonl) · [Independent server](../measurements/kv/plain.jsonl)

## How much memory did the conversation take?

We also kept the shared policy on across the five saved prefixes in order. This retained the GPU mirror between turns. Each turn restored a host snapshot while the GPU allocation remained in place.

| Input | Pages retained | Page memory | Triplet capacity borrowed | Expert capacity remaining |
|---:|---:|---:|---:|---:|
| 128 | 178 | 11.125 MiB | 2 | 3,448 |
| 512 | 352 | 22.000 MiB | 2 | 3,448 |
| 2,048 | 554 | 34.625 MiB | 4 | 3,446 |
| 4,096 | 636 | 39.750 MiB | 4 | 3,446 |
| 8,192 | 678 | 42.375 MiB | 4 | 3,446 |

The final high-water reservation cost **44.30 MiB** of expert space after rounding to whole triplets. The active row contents accounted for 39.05 MiB. The numbers exclude query/score buffers, host shadows, full host KV and all other workspace. The controller evicted two resident experts on the first turn and two more on the third. Switching back to CPU mode allowed the expert pool to refill to 3,450.

**Cold access still matters.** The first four turns in the separate [growth sequence](../measurements/kv/growth.jsonl) read 2.02–4.81 GB per reply during decode and recorded 136.61–192.52 ms ITL. The 8K reply happened to be disk-free. Comparing the first and last turns in isolation would therefore be misleading.

## Controls and rejected designs

- **First kernel.** A synthetic F16/F16 check missed the fact that the model uses F32 queries with F16 keys. The first real CPU shadow comparison caught this. The retained kernels match the mixed-precision dot and the four-chain AVX-512 reduction order. [All 24 corrected cases](../measurements/kv/scores.txt) matched the reference over 6,193,152 values including the four tilings. A mismatched library build also failed its interface check before it produced usable measurements.
- **Index-based cache.** The first correct implementation identified rows by tensor position and ran all 64 score heads on the GPU before the CPU could continue. It was slower. At 4,096 tokens the host path measured 92.02 ms and shared memory measured 107.81 ms. The device received about 0.78 GB of row data per reply due to repeated changes in the selected rows at a given position.
- **Exact content reuse.** The second implementation uses a fingerprint to locate candidates and compares all 1,024 bytes before a hit. Reordered rows can retain a device address. At 4,096 tokens the [32-head replay](../measurements/kv/half.jsonl) transferred about 131 MB per reply. The host measured 102.66 ms and shared memory measured 95.14 ms in that process. Both scheduling and row lookup changed, so the timing alone cannot assign credit to one change.
- **Head split.** At 512, 2,048 and 4,096 tokens we tried 16, 32, 48 and 64 GPU score heads, forward and reverse. Forty-eight won each sweep. We then tested 48 again with four orderings and included an unseen 8,192-token turn. The 64-head sweep at 4,096 had one 327,680-byte read. The confirmation runs had zero decode reads across all 60 timed replies.

## How to interpret the timings

The client built a growing code-review exchange from public files. At every level it froze a prefix eight input tokens short of the full question. Each measured reply restored that prefix and processed the same eight remaining input tokens. Snapshot restore is outside the streaming timer. Building the last 8,184-token prefix reused 4,127 earlier tokens and took about 351 seconds including its save. The short TTFT in the repeated probes measures the cached suffix, not a fresh 8K prompt.

Each mode used temperature zero, seed 42, one execution slot, two draft tokens and the same model files. Checks cover inputs, answers, cache hits, event counts, draft proposals and acceptances. Each length has different text and draft behavior. Compare columns at the same length. The 8K turn accepted 18 of 26 draft tokens, compared with 16 of 29 on the 4K turn.

The CPU column shares an experimental process with the other modes. GPU workspaces remain allocated and this path includes the controller and synchronization checks. A separate unmodified **97a6cce** server ran the same saved inputs three times per level after warm-up. Its medians were 68.57, 77.86, 83.18, 92.22 and 83.39 ms. Using this control, the shared configuration was 5.8% slower at 128 and 2.9–3.5% faster from 2K through 8K. Its 8K P95 was 202.69 ms versus 204.33 ms for the unmodified server. All fifteen timed control requests were free of decode reads. The load order, host memory history and driver scheduling can affect the result across processes. No global page cache was dropped.

[Build and replay](../experiments/kv/README.md) · [Numerical and timing audit](../analysis/kv_experiment.py) · [Raw control and pilot records](../measurements/kv/)
