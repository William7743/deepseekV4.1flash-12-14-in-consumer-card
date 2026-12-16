# DeepSeek V4.1 Flash 1214 on one MTT S4000

[中文实验说明](docs/zh.md) · [Timing data](analysis/data.jsonl) · [Reproduction](docs/reproduce.md) · [Kernel notes](docs/kernels.md)

How much faster can a single user receive a reply when the model is several times larger than GPU memory? This repository contains experiments on **one Moore Threads MTT S4000**, the [Q2_K_S GGUF of DeepSeek V4.1 Flash 1214](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1214-GGUF), and a patched [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/1f073164f92910765f9d4bbb1813af7b911f0d12).

The fastest measured warm configuration in this series reached **105.9 ms median request ITL** and **9.46 median decode tokens/s**. The reference configuration measured **186.8 ms**. That is a 43.3% reduction in typical inter-token latency on two repeated short prompts. **70 tokens/s remains an open target.** It would require an average of at most 14.29 ms per output interval.

## What changed

The main model has 298 GB of weights on disk. The host has a 100 GiB RAM limit, 15 CPU cores of quota and 48 GiB of GPU memory. On this machine a large part of decode time goes into reading weights. We tested CPU affinity, expert placement, VNNI processing of packed Q8 weights, speculative decoding and a dedicated MUSA output projection. The fastest configuration keeps the routed experts on the CPU and uses the GPU for the output head. The GPU does real computation even though the whole-layer offload count is zero.

| Profile | Median request ITL | P95 gap | Median decode | Measurement key |
|---|---:|---:|---:|---|
| 10 layers of routed experts on GPU | 186.8 ms | 198.0 ms | 5.35 tok/s | affinity2, default |
| Same placement, CPU socket 1 | 168.6 ms | 178.6 ms | 5.93 tok/s | affinity2, 1 |
| CPU experts and packed dense weights | 138.1 ms | **150.3 ms** | 7.24 tok/s | control |
| DSpark, up to 5 candidates | 115.9 ms | 432.9 ms | 8.67 tok/s | specflow |
| DSpark, up to 2 candidates | 115.5 ms | 270.2 ms | 8.67 tok/s | twoflow |
| DSpark 2, repeat after restart | 112.2 ms | 268.1 ms | 8.93 tok/s | finalmeasure |
| DSpark 2, packed GPU head and large attention projections | 108.8 ms | 256.5 ms | 9.21 tok/s | dmaflow |
| DSpark 2, packed GPU head only | **105.9 ms** | 246.6 ms | **9.46 tok/s** | headflow |

Each row uses four repeated requests with no recorded storage reads during decode. The client sent one request at a time. Every input was 34 tokens, with prefix reuse disabled, and every output reached the 32-token cap. The same prompt produced the same output hash across the tested configurations. The attention cache was configured for 1,048,576 tokens in host memory. The tests here used short prompts only.

**Warm results overstate performance on new work.** Across all eight requests in the head-only run, the median ITL was 117.0 ms and the P95 visible gap was 847.2 ms. The first four requests included 13.16 GB of reads during decode. No server-wide or host-wide cache reset was attempted. Different memory residency, test order and CPU placement limit comparisons. These are small local experiments, with no general quality or production performance claim.

## Speed and smoothness

Speculative decoding can verify several tokens at once. This produces clusters of rapid updates separated by longer waits. For interactive use, consider both typical ITL and the distribution of gaps between visible updates.

| Same 32-token reply | Mean ITL | Longest gap |
|---|---:|---:|
| Ordinary decode | 138.2 ms | 145.8 ms |
| DSpark, up to 5 candidates | 125.9 ms | 436.5 ms |

![Client event intervals for the same answer, ordinary decode versus DSpark](docs/ITL-arrivals.png)

The chart uses request 7 from control and specflow. Both streams had 32 nonempty text events. A text event may contain multiple tokens on a different server. See [metric definitions and sample selection](analysis/README.md).

## Start with the measurements

No GPU or third-party Python packages are needed to audit the archived timings.

```sh
python3 analysis/summarize.py
python3 analysis/routes.py
python3 -m unittest discover -s analysis
python3 -m unittest discover -s scripts
```

To build and run, follow [the reproduction guide](docs/reproduce.md). The patches target one pinned source revision. The experiments use an independent client for the timing tables above. The [AIPerf AgentX check](docs/agentx.md) averaged 673 ms ITL on two overlapping requests. The warm speedup did not carry over to this pair.

The [routing analysis](docs/routes.md) compares the experts selected by the two prompts. The [fresh-build check](docs/reproduce.md#fresh-build-check) records the first pair after an independent rebuild, including the cost of accessing cold weights.

## Scope and attribution

The source modifications are experimental. Neither model weights nor access credentials are included. The upstream ggml/llama.cpp code is covered by the [MIT license](LICENSE). See [related work and limitations](docs/kernels.md) for provenance, including earlier work on recurrent-state checkpoints. Contributions that provide reproducible traces with different prompts and hardware are welcome.
