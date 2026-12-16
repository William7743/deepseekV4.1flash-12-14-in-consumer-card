# Kernel and cache experiments

## Changes relative to the pinned llama.cpp tree

| Patch | Intervention | Guard or limitation |
|---|---|---|
| 0001 | Use a low-shared-memory softmax fallback on MUSA, add opt-in lazy startup and an FP32 routed Q2_K implementation. | Validated on mp_22. The original setup failed while requesting a larger dynamic shared memory limit. |
| 0002 | Capture an additional recurrent checkpoint when a long shared prefix cannot be restored. | Opt-in with S4000_ADAPTIVE_PREFIX=1. Text-only experiment with a 64-token minimum gap between the matched and restored lengths. |
| 0003 | Add AVX-512 VNNI packing for dense Q8_0 projections, small verification batches and selected-expert read hints. Provide optional alternative MUSA kernels. | Extra packed copies cost about 7.2 GiB of host RAM in the measured CPU profile. Results depend on locality. |
| 0004 | Allow selected Q8_0 weights to be packed and kept on the S4000. CPU graph workers submit a small synchronous GPU operation without repeatedly partitioning the graph. | Explicit Linux x86-64 opt-in. Loads a local shared library. Tested for one device and one slot. |

The implementation under [bridge](../bridge/) separates the two 16-byte halves of each Q8_0 block from its FP16 scale. The host stages the small quantized activation through mapped memory. A MUSA kernel computes signed dot products, scales each block, and reduces within groups of 16 or 32 lanes. The result is written to mapped host memory and synchronized before the CPU graph continues. We keep the original data available for the fallback path. This is a different placement strategy from assigning the entire layer to a GPU backend.

## Why a numerical gate matters

In an isolated Q8 test on the original MUSA path, two single-row shapes gave large relative errors and some batched outputs were nonfinite. That setup was excluded. The alternative kernels were checked against reference calculations before model tests. The [packed bridge test](../bridge/test.cpp) uses a fixed pseudo-random input, six shapes, batches of 1 to 6 and samples every seventeenth row. The [recorded log](../measurements/packed-q8.txt) covers 36 cases. It is a kernel check on quantized inputs. It cannot establish model quality. A separate CPU AMX experiment hit an assertion and was dropped.

The headline speed is for the output head only. Assigning more projections to the bridge can add transfers and synchronization. The data support measuring placement on the target workload. They do not establish a universally optimal split.

## Prefix checkpoint example

A 160-token synthetic lookup task had a shared prefix of 149 tokens. The usable checkpoints in the baseline were at 1 and 156. The branch at 149 invalidated the later checkpoint. With the experiment enabled, the server saved a new checkpoint while re-evaluating that shared span. The next matching request reused 149 tokens. This reduces repeated prefill and affects time to first token. The ITL experiments disable prompt reuse.

There is clear prior art. [llama.cpp PR 24035](https://github.com/ggml-org/llama.cpp/pull/24035) describes saving state at a recovered longest common prefix. [PR 34087](https://github.com/ggml-org/llama.cpp/pull/34087) explores capturing checkpoints during prefill. [SGLang PR 55741](https://github.com/sgl-project/sglang/pull/55741) discusses preserving states near shared branches. Our patch tests a specific conditional trigger in this build. We make no priority claim.

## Interpreting the bandwidth test

The [streaming microbenchmark](../measurements/bandwidth.txt) measured up to 744.61 GB/s for contiguous GPU reads, roughly 55 GB/s for pinned host-to-device copies and 160 to 177 GB/s for the CPU read loop. Each number is the best repeat in a synthetic test. Actual model execution includes sparse routing, quantization, arithmetic and synchronization. These rates should never be reported as token throughput.
