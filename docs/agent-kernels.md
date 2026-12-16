# Reusing visible keys across 64 query heads

**For 8,196 input tokens and 28 generated tokens, HTTP completion time fell from 286.64 to 183.16 seconds in one paired test.** The first content event arrived 106.33 seconds sooner. Server decode time increased by 2.85 seconds. The prompts, output text, token counts, number of DSpark proposals and accepted tokens matched. All timings below were measured with one Q2_K_S target and the original DSpark file on one S4000.

## End-to-end observations

Both processes used a logical batch of 16,384, physical chunks of 512, four checkpoint slots, a 64-token branch setting and a two-token draft limit. Each process ran the three shortened calls serially, then processed the 8K input. The only computational change in this pair was the pilot CPU attention path. The candidate also logged occasional shapes. Both processes had access to the system page cache. Background compilation was paused during the three-call pair. The 8K control overlapped a brief single-core build on another CPU set. These are single observations for each condition.

| Input → output | Reused | Control TTFT | Candidate TTFT | Control TTOT | Candidate TTOT |
|---|---:|---:|---:|---:|---:|
| 2,052 → 28 | 0 | 84.77 s | 71.01 s | 97.44 s | 82.99 s |
| 2,180 → 63 | 2,048 | 14.37 s | 8.36 s | 24.80 s | 16.61 s |
| 2,180 → 44 | 2,112 | 6.67 s | 4.22 s | 13.78 s | 10.74 s |
| 8,196 → 28 | 0 | 279.27 s | 172.94 s | 286.64 s | 183.16 s |

The three-call window shortened from 136.04 to 110.35 seconds (18.9%). Server storage reads fell from 109.97 to 100.09 GB. In the 8K pair they rose from 50.96 to 57.78 GB while TTOT fell 36.1%. These are direct HTTP replays of shortened [AgentX inputs](agent-ttot.md). The control and the pilot have their own [control](../measurements/agent-ttot/b16tail/) and [candidate](../measurements/agent-ttot/sp16/) records. No tool correctness can be inferred from synthetic text.

A [separate process](../measurements/agent-ttot/ref512/) with a 512-token logical batch and default checkpoint offsets reused 2,048 tokens on the last request. Increasing the logical batch and moving the earlier checkpoint allowed reuse of 2,112. All three text hashes changed between these configurations. We exclude the batch and checkpoint comparison from the speedup.

## Why the attention calculation changes

[Capture 12](agent-ttot.md#trace-the-prompt-and-the-first-tool-results) showed 5.15 seconds in attention out of 12.83 seconds of third-call prompt graphs. The tiled reference processes groups of 64 queries. It skips a tile when every mask entry in that tile is hidden. If the visible keys differ by query, that condition becomes rare.

The new AVX-512 path processes one position across all 64 heads. It packs the visible F16 key/value rows once, in their original order, computes FP32 dot products and expands the scores into their original 64-column groups for softmax. This keeps the original reductions, normalizations, rescaling steps and attention sinks. It compacts probabilities again for the value product. A binary mask, a shared key/value tensor and at most 640 visible entries per query are required. The normal implementation handles other inputs.

| Synthetic shape | Visible keys per query | Tiled median | Guarded median |
|---|---:|---:|---:|
| 128 queries × 1,024 keys | 640 | 46.03 ms | 11.60 ms |
| 128 × 4,096 | 640 | 196.35 ms | 16.54 ms |
| 64 × 16,384 | 640 | 389.36 ms | 15.91 ms |
| 64 × 66,560 | 640 | 1,559.70 ms | 26.02 ms |

These isolated tests use a contiguous 128-key window and randomly distributed extra live keys. The [pilot](../measurements/agent-ttot/sparse-pilot.csv) processed one unusual mask a row at a time, increasing a 7.33 ms case to 78.12 ms. The [guarded revision](../measurements/agent-ttot/sparse-guarded.csv) validates the mask before the first write and falls back for the entire graph. That case then took 7.24 ms against 7.32 ms. All 52,723,712 FP32 outputs from the 19 guarded trials were bitwise equal to the reference. The first local harness omitted ggml_cpu_init and left the reference half-precision lookup table uninitialized. The archived tests call it before either implementation.

## Score long history on the S4000

The lightning indexer computes a weighted score over 32 heads before top-k selection. The CPU path now reuses four keys across prompt positions. The MUSA kernel assigns groups of 16 lanes to the F32 reduction and keeps the same addition order. For the four-key GPU configuration, eight rows of 16 lanes each work on 32 keys per block. The original 2D copy of strided keys dominated time. Packing the 128 half values per key on the host first removed most of that overhead.

| Query count × key count | Original CPU | Four-key CPU | GPU with 2D copy | GPU with contiguous transfer |
|---|---:|---:|---:|---:|
| 512 × 4,096 | 148.61 ms | 27.78 ms | 231.75 ms | 9.69 ms |
| 512 × 16,384 | 589.58 ms | 113.10 ms | — | 35.16 ms |
| 64 × 66,560 | 304.96 ms | 51.94 ms | 3,637.54 ms | 22.90 ms |

Values are the second pass on the same synthetic input and include data movement and mask application. The 2D column comes from the [first driver](../measurements/agent-ttot/index-2d.csv). Other columns use the [packed driver](../measurements/agent-ttot/index-packed.csv) and [16K test](../measurements/agent-ttot/index-medium.csv). The direct operator tests saw zero differing FP32 scores. They do not measure client latency. The HTTP table above predates the indexer changes.

[Build and test](../experiments/agent/README.md) · [Recompute results](../analysis/agent_kernels.py) · [What the client measures](agent-ttot.md)

[Combined kernel trial and alternate engines](agent-engines.md)
