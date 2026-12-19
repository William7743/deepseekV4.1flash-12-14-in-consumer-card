# DeepSeek V4.1 Flash 1214 on one MTT S4000

**19 December · [Faster verification after 132K](docs/verification.md)** The same active settings cleared 31 tokens/s on **two of six** unseen coding requests. Python reached **31.31** and Rust **31.33**. Median decode across the six rose from 24.00 to 30.29 versus the installed profile. The new verification changes alone improved median decode by 3.57% on the first three problems. Long decode was 0.22% lower overall. The installed profile remains unchanged. [Code](experiments/verification/README.md) · [Measurements](measurements/verification/README.md) · [中文结果](docs/zh.md)

**19 December · [Rattle and the first coding request after 132K](docs/rattle.md)** The larger host expert cache eliminated 1,780 recorded repeat reads and improved streaming on all three fresh prompts. Median decode rose from **28.58 to 28.96 tokens/s**, with a best of **30.23**. Long replies passed both checks, but median coding response time increased by 960 ms. A separate Rattle gate experiment slowed median decode by 1.56%. Both profiles remain experimental. [Rattle](experiments/rattle-policy/README.md) · [Host cache](experiments/rattle-reserve/README.md) · [中文记录](docs/zh.md)

**19 December · [How many DSpark proposals should the target verify?](docs/spec-policy.md)** The cost-based policy raised median decode from **29.38 to 30.40 tokens/s** across three new questions. It saved two verification passes on Rust and slowed decode on Python and Go. Go reached 32.33 tokens/s. The new policy remains experimental. [Build](experiments/spec-policy/README.md) · [Measurements](measurements/spec-policy/README.md) · [中文记录](docs/zh.md)

**19 December · [One unseen coding request crossed 31 tokens/s](docs/compute.md)** After 132K traffic the optimized build delivered Python at **33.37**, Rust at **29.98** and Go at **26.92 tokens/s**. Each matched the controls’ output and finished sooner. Median decode rose 1.31% over the same build with the new compute features off. Long decode was 0.34% below the installed profile. The changes remain experimental. [Implementation](experiments/compute/README.md) · [Measurements](measurements/compute/README.md) · [中文结果](docs/zh.md)

**19 December · [Earlier asynchronous expert reads on the S4000](docs/early-io.md)** With the same candidate build, earlier submission reduced empty I/O polls by **87%** while median decode fell from **25.55 to 24.71 tokens/s** on two new questions. Six helper threads reached **26.96 tokens/s** on a separate Go question, with a longer full reply. The installed Go response differed. The speed and long-context criteria remain unmet. [Build](experiments/early-io/README.md) · [Timing records](measurements/early-io/README.md) · [中文结果](docs/zh.md)

**19 December · [Can expert selection start earlier?](experiments/early-route/README.md)** Inspired by MiniMax MFlashKV, we moved independent work between expert selection and the first expert multiplication. The CPU prototype matched all **96 active comparisons** and **12 fallback checks** on synthetic weights. The patch changes graph order only. Earlier disk reads and S4000 speed remain untested. [Patch](experiments/early-route/early-route.patch) · [Graph order](experiments/early-route/graph_order.csv) · [中文记录](docs/zh.md)

**18 December · [Faster coding, slower long returns](docs/pass-cost.md)** The candidate improved median decode from **24.23 to 26.13 tokens/s** on four new tasks. The fastest reached 26.82. A familiar development task reached 31.64, but the same configuration slowed the harder task. All eight measured long replies slowed down. A clean rebuild revealed an older attention selector in the experimental binary. The original service stays live. [Reproduce both source variants](experiments/pass-cost/README.md) · [Check 30 pairs](measurements/pass-cost/README.md) · [中文结果](docs/zh.md)

**18 December · [Applying a MiniMax MFlashKV scheduling idea to local expert reads](docs/async-experts.md)** The combined candidate decoded four new tasks **9.0% faster at the median**, from 22.33 to 24.34 tokens/s. All replies finished sooner. P95 pauses grew on all four, and the median long return took 79 ms longer. None reached 31 tokens/s. The original build stays live. [Read-only implementation](experiments/async-experts/README.md) · [Verify 11,517 completions](measurements/async-experts/verify-io52.json) · [中文结果](docs/zh.md)

**18 December · [Can one more draft token get us to 31?](docs/routed-flow.md)** Four unseen coding replies decoded faster after a 132K conversation. Median decode rose from **24.09 to 24.83 tokens/s** and pooled P95 fell from **189.49 to 179.42 ms**. A familiar development task reached 31.335 tokens/s. **None of the four unseen tasks reached 31** with either proposal limit. The previous build stays live because median long decode fell 0.32%. [Build](experiments/routed-flow/README.md) · [Audit the timings](measurements/routed-flow/README.md) · [中文结果](docs/zh.md)

**18 December · [First coding request in every process](docs/switch-intervals.md).** On four held-out tasks, the median rate rose from **23.20 to 25.42 tokens/s**. Mean output spacing fell from **43.14 to 39.38 ms** at the request median. All four first coding replies and all eight timed long continuations improved. The best coding result was **26.71 tokens/s**. The 31 tokens/s target remains open. [Reproduce the build](experiments/switch-intervals/README.md) · [Inspect 38 matched pairs](measurements/switch-intervals/README.md) · [中文结果](docs/zh.md)

**18 December · [What makes a single user wait after 132K tokens?](docs/lookahead.md)** On six new coding requests, median first text fell from **5.87 to 4.27 s** and full response time from **12.95 to 10.76 s**. Decode rose from **20.49 to 21.17 tokens/s**. All six replies finished sooner. One streamed more slowly. Neither first reply in a fresh process reached 31. On a separate synthetic 1,536-token tool return, first text fell from 61.59 to 29.71 s. [Run the comparison](experiments/lookahead/README.md) · [Inspect the 34 matched pairs](measurements/lookahead/README.md) · [中文结果](docs/zh.md)

**18 December · [One tool call and two independent results at 128K](docs/agent-log-task.md).** On a generated build log, the model found the right run ID in 131,103 input tokens. Time to the first complete answer was 2,556.89 s with an empty slot and 5.75 s with a matching in-memory prefix. Both result branches passed on both attempts. The initial prefill alone took 2,546.98 s.

**17 December · First reply to a new coding task.** On 12 held-out tasks after a 132K conversation, median decode speed rose from **7.94 to 16.89 tokens/s**. Median complete response time fell from 31.64 to 13.34 seconds. The two first coding requests in fresh processes reached 18.19 and 19.71 tokens/s. **0 of 12 reached 31.** Median long-continuation speed moved from 12.23 to 12.27. [Read the paired comparison and the XPool-inspired memory tests](docs/first-use.md) · [Build and run](experiments/first-use/README.md) · [Verify all 12 pairs](measurements/first-use/README.md)

**17 December · Returning from a 132K conversation to code.** All 12 immediate returns to a learned Python task cleared 21 decode tokens/s. Median **22.49**, minimum **21.92**. The two long branches improved from 13.04 and 12.55 to **13.54 and 13.08**. The first encounter with the Python question after long-only traffic ran at **6.44**. [Results, cold starts and limits](docs/adaptive.md) · [Build and run](experiments/adaptive/README.md) · [Verify the measurements](measurements/adaptive/README.md)

A new SQL task had previously slowed both long replies to under 8 tok/s. Checking the shared weight shard and leaving space for the next restore brought them to 13.36 and 12.90 in that sequence. The policy uses four DSpark proposals for short prompts and two for longer ones on a single S4000. [See the SQL switches](measurements/adaptive/reserve-code/sql.jsonl)

[Fixed-profile coding and KV study](docs/residency.md) · [Engine compatibility](docs/engine-compatibility.md) · [Optional coding profile](experiments/residency/README.md) · [Recompute the results](analysis/residency_sweep.py)

**17 December · Workload order matters.** One fixed four-proposal profile reached **21.46 tokens/s** across six warm responses to the same Python prompt. Its first response ran at 3.73 tokens/s. In matched four-proposal tests the new graph path reached 18.46 after a long conversation and 21.08 when coding came first. In a separate long-session experiment, validating index keys during GPU scoring improved decode by 0.56–1.38%. This earlier general-purpose profile used two proposals.

[中文实验说明](docs/zh.md) · [132K continuation report](docs/continuation.md) · [Build and run](experiments/continuation/README.md) · [Measurements](measurements/continuation/) · [Offline checks](analysis/continuation_report.py)

**17 December 2026 · One user, 132,227 input tokens.** With 132,159 positions reused, guarded prefill and the same two-token draft, two matched replies improved from 10.87 to **12.94 tokens/s** and from 10.47 to **12.37 tokens/s**. Time to first token fell from about 5.05 to 3.27 s. These are two warm pairs per reply. The initial requests read tens of GB. The [native AIPerf AgentX check](docs/continuation.md#aiperf-measured-a-different-workload) used a separate short, overlapping workload. The 70 tokens/s goal remains open.

[Agent tool loops](docs/agent-workflows.md) · [AgentX sparse prefill](docs/agent-kernels.md) · [AgentX end-to-end measurements](docs/agent-ttot.md) · [DSpark proposal limits and three coding traces](docs/decode-proposals.md) · [CPU and GPU tuning log](docs/decode-tuning.md) · [Moore Threads muPTI trace workflow](experiments/mupti/README.md)

How much faster can a single user receive a reply when the model is several times larger than GPU memory? This repository contains experiments on **one Moore Threads MTT S4000**, the [Q2_K_S GGUF of DeepSeek V4.1 Flash 1214](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1214-GGUF), and a patched [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/1f073164f92910765f9d4bbb1813af7b911f0d12).

> **Upgrade note.** If you built the hybrid path at bb3fb17, rebuild with [the lifecycle fix](docs/hybrid.md#server-lifetime). The earlier revision could crash during shutdown.

## Current result on one S4000

The **tensor-engram-decode** build reached **18.11 tokens/s** on the last four X/Y replies in a fresh process and **16.96 tokens/s** when returning after other tasks. The last four 128-token coding replies reached **17.45 tokens/s**. These windows had zero process reads and no prompt reuse. The first short reply ran at 3.30 tokens/s. All 51 checks matched. We kept the original model, precision and two-token draft limit. The 70 tokens/s target remains open.

[Client measurements, cold starts and caveats](docs/decode-release.md) · [Build the two patches](experiments/decode/README.md) · [Recompute the numbers](analysis/decode_release.py)

## Earlier tensor-engram deployment

The earlier **tensor-engram** profile reached **16.27 tokens/s** at **61.61 ms median ITL** over the last four short replies. A repeat after three other tasks reached **15.84 tokens/s** with a 146.56 ms P95 gap. The earlier live service recorded 12.11 tokens/s over the same window. All short answers matched their references. Each four-reply window had zero storage reads. The target of 70 tokens/s remains open.

| X/Y single-stream probe | Median ITL | P95 gap | Median decode | Storage reads |
|---|---:|---:|---:|---:|
| Earlier service, last four | 83.00 ms | 191.57 ms | 12.11 tok/s | 0 GB |
| Tensor-engram, last four | **61.61 ms** | **141.99 ms** | **16.27 tok/s** | 0 GB |
| Earlier service, all eight | 82.33 ms | 191.00 ms | 12.16 tok/s | 0 GB |
| Tensor-engram, all eight | 64.76 ms | 594.50 ms | 15.44 tok/s | 31.17 GB |

The first two requests after the switch reached 3.44 and 4.32 tokens/s. The previous service was already warm. These runs kept the same model and two-token draft cap. A separate coding probe and an AIPerf AgentX excerpt stress different parts of the system. [Live validation and workload comparison](docs/tensor-release.md) · [Build and launch](tensor/README.md) · [Engine details](docs/tensor.md) · [Measurements](measurements/tensor/) · [Rejected changes](experiments/README.md)

The new path uses 16-row matrix instructions on the original Q2 expert blocks, paired gate/up work, grouped AVX-512 dots and linked Q8 output projections. On a matched, instrumented Y reply the two measured groups fell from 114.79 to 76.41 ms per step. The entire step would need to finish in 34.07 ms at its acceptance rate to sustain 70 tokens/s. [Step breakdown](docs/tensor.md#where-the-time-goes)

The first tensor build and the optional engram split are measured separately. On the local AgentX excerpts the compatible wide profile gave 257.83 ms mean ITL. Adding the engram split gave 268.80 ms. The [earlier hybrid study](docs/release.md) is retained for comparison.

## Single-user KV memory experiment

[Five-turn ITL study](docs/kv-placement.md) · [Experimental build and replay](experiments/kv/README.md) · [Measured records](measurements/kv/)

We tested a GPU mirror of selected KV rows with attention scoring split across the CPU and GPU. At 2,048–8,192 input tokens, sharing the expert allocation lowered median ITL by 3.3–3.5% relative to the in-process CPU path. At 128 tokens it raised ITL by 3.3%. A spare-memory control produced similar results. The ordinary launch profile still uses host KV.

## First series and controls

The main model has 298 GB of weights on disk. The host has a 100 GiB RAM limit, 15 CPU cores of quota and 48 GiB of GPU memory. On this machine a large part of decode time goes into reading weights. We tested CPU affinity, expert placement, VNNI processing of packed Q8 weights, speculative decoding and a dedicated MUSA output projection. The packed bridge runs the output head on the GPU. The optional hybrid path adds a GPU cache for frequently routed experts and divides three attention projections by row. Both use real GPU kernels with a whole-layer offload count of zero.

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

A [four-cap comparison](docs/draft-width.md) tested 32 replies on the hybrid path. The two-token cap had the lowest median ITL across every reported window.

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
python3 analysis/hybrid.py
python3 analysis/budget.py
python3 analysis/widths.py
python3 analysis/assignment.py
python3 analysis/release.py
python3 analysis/installed.py
python3 analysis/tensor_results.py
python3 analysis/tensor_trace.py
python3 analysis/tensor_validation.py
python3 -m unittest discover -s analysis
python3 -m unittest discover -s scripts
```

For the earlier profiles, follow [the initial reproduction guide](docs/reproduce.md). The patches target one pinned source revision. The experiments use an independent client for the timing tables above. The [first AIPerf check](docs/agentx.md) was followed by [a payload-verified comparison](docs/agentx-matched.md). Both greedy replays completed sooner on the hybrid profile, while the direction of the change in mean ITL varied by run.

The [routing analysis](docs/routes.md) compares the experts selected by the two prompts. The [fresh-build check](docs/reproduce.md#fresh-build-check) records the first pair after an independent rebuild, including the cost of accessing cold weights.

## Scope and attribution

The source modifications are experimental. Neither model weights nor access credentials are included. The upstream ggml/llama.cpp code is covered by the [MIT license](LICENSE). See [related work and limitations](docs/kernels.md) for provenance, including earlier work on recurrent-state checkpoints. Contributions that provide reproducible traces with different prompts and hardware are welcome.
