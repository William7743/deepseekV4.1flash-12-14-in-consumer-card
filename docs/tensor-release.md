# S4000 single-service validation

**The installed single stream delivered about 16 tokens/s with resident weights.** The last four short replies measured 16.27 tokens/s and a repeat measured 15.84 tokens/s. The earlier live service measured 12.11 tokens/s over the same window. The first measured increase was 34.4%. We did not reach 70 tokens/s.

This report covers one MTT S4000 with 48 GiB of device memory. The host cgroup allows 100 GiB of RAM and 15 logical CPUs of quota. We used 14 workers on the same socket. The target was [DeepSeek V4.1 Flash 1214 Q2_K_S](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1214-GGUF), six previously verified shards totaling 298,014,272,672 bytes. The draft was DSpark for the same version. We kept one execution slot, a maximum of two greedy draft tokens, and host KV storage. The configured context is 1,048,576 tokens. The longest input here was 462 tokens.

## What the client saw

Each run alternated X/Y four times, one request at a time. Each prompt expanded to 34 tokens. Generation produced exactly 32 tokens with prefix reuse disabled. The client required 32 nonempty text deltas and checked the response digest. The running server was the only inference process for this model during each live test.

| Service and window | Request ITL, median | Gap P95 | Median tokens/s | Process reads |
|---|---:|---:|---:|---:|
| Previous, all eight | 82.33 ms | 191.00 ms | 12.16 | 0 GB |
| Current, all eight | 64.76 ms | 594.50 ms | 15.44 | 31.17 GB |
| Previous, last four | 83.00 ms | 191.57 ms | 12.11 | 0 GB |
| **Current, last four** | **61.61 ms** | **141.99 ms** | **16.27** | **0 GB** |
| Current repeat, all eight | 63.94 ms | 150.07 ms | 15.65 | 0 GB |
| Current repeat, last four | 63.23 ms | 146.56 ms | 15.84 | 0 GB |

We repeated the eight-request sequence on the same live process after three intervening tasks. The process read counter stayed flat for the entire repeat. The first two requests after the new deployment ran at **3.44 and 4.32 tokens/s**. The previous service was already warm. No system-wide cache reset was performed. The all-eight comparison therefore mixes different storage conditions. Its larger tail matters to an interactive user. In each final-four window the observed read counter stayed flat, but different weights could still be held on the CPU and GPU.

For each response, divide the time from its first to last output event by 31. Take the median of these request means for ITL. Compute each rate separately as 31 divided by the elapsed time and take its median. P95 pools all event gaps using nearest rank. Four requests contribute 124 gaps. With speculative decoding, events can arrive together. Average ITL does not guarantee a smooth stream.

[Earlier live events](../measurements/tensor/previous-live.jsonl) · [Installed events](../measurements/tensor/live-engram.jsonl) · [Repeat events](../measurements/tensor/live-repeat.jsonl) · [Validation receipt](../measurements/tensor/installed-checks.json)

## Workload sensitivity

The installed profile includes two extra engram KV matrix splits. Compare it to the preceding tensor build using the same workload.

| Probe | Preceding tensor build | With 80% of both engram projections on GPU |
|---|---:|---:|
| Warm X/Y rate in one alternating process, eight replies per setting | 15.85 tokens/s | 16.20 tokens/s |
| Warm X/Y P95 event gap | 145.62 ms | 143.58 ms |
| Same code prompt, first decode | 3.56 tokens/s | 3.58 tokens/s |
| Same code prompt, third decode | 15.79 tokens/s | 16.16 tokens/s |
| AgentX excerpt mean ITL with wide prefill | 257.83 ms | 268.80 ms |
| AgentX measured phase | 41.33 s | 43.03 s |

The X/Y split comparison alternates both paths in one process after six settling requests. Five of eight matched ITLs were lower with the added split. The coding and AgentX runs started new server processes. The smaller X/Y gain and the slight AgentX regression both warrant caution. The live default favors warm single-stream generation. The measured `tensor-wide` path remains available for the AgentX comparison.

**AgentX control.** The same AIPerf 0.15.0 excerpt ran on the older hybrid-wide build before and after the new tensor-wide test. The two measured requests took 109.62 and 103.17 seconds in those controls. Their mean ITLs were 468.65 and 451.92 ms. Each comparison used identical request bodies, cache counts and generated text digests, including one warm-up. Both controls shared the same optimized observation. AIPerf's wall-clock output throughput for the optimized run was 1.185 tokens/s because it includes prompt processing and waiting. The replay is a diagnostic with local overrides and two measured calls. It is ineligible for a full AgentX leaderboard comparison.

[Engram alternating requests](../measurements/tensor/engtest.jsonl) · [Coding requests](../measurements/tensor/eg-long.jsonl) · [Earlier control](../measurements/tensor/agentx-final.json) · [Later control](../measurements/tensor/agentx-reverse.json) · [Wide engram comparison](../measurements/tensor/agentx-engram.json)

## What limits the single stream?

In [the compatible tensor trace](tensor.md#where-the-time-goes), taken before adding the optional engram split, the same Y response used 13 verification steps for 31 intervals. Routed experts fell from 60.07 to 34.50 ms per step. The large query and output projections, shared projections and router fell from 54.73 to 41.91 ms. The overall client interval per step fell from 186.23 to 140.12 ms. The engram projections are counted under other target work in the trace.

At that acceptance rate, 70 tokens/s would require **34.07 ms per complete step**. Holding other timings fixed, even zero time for the two measured groups would still leave 63.71 ms. This diagnoses the current execution schedule. The estimate says nothing about the physical upper bound of the device or another engine.

![Old and optimized verification time by group, with a 34.1 ms target for this reply](S4000-verify-time.png)

## What passed

- The public code for the installed version is [97a6cce](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/tree/97a6cce5ff79684b7e778993f73971283411ecc6/tensor). The earlier tensor implementation completed a clean build. The optional projection extension was rebuilt incrementally. We then reapplied its patches on another clean checkout and checked the affected sources and headers.
- The [numerical log](../measurements/tensor/engram-numeric.txt) records 75 exact cases with 4,987,648 compared output values. No unequal element was observed in these cases. Another 36 scalar-reference checks used a relative tolerance, with maximum relative error 2.43 × 10⁻⁷ or less.
- The live checks verified the loaded libraries and profile, two startup questions, eight streaming responses and the earlier [three held-out tasks](../measurements/release-checks.json). The arithmetic, code and JSON results matched their prior text hashes.
- A 28-token local probe saved 22 KV tokens, restored and reused all 22, and produced the same next piece. This tests one short continuation. These checks provide no general model-quality or long-context guarantee.
- The adaptive eviction policy and extra look-ahead hints remain [separate experiments](../experiments/README.md). The current service uses fixed slot ownership after admission.

## Reproduce and audit

Follow the [build guide](../tensor/README.md), then run `LEAN_PACK=1 bash tensor/serve.sh tensor-engram` for ordinary generation, or select `tensor-wide` for the measured AgentX comparison. Set MODEL, DRAFT, CPU_LIST, THREADS and PORT for the machine before launching. The two profiles run separately.

```bash
python3 analysis/installed.py
python3 analysis/tensor_results.py
python3 analysis/tensor_trace.py
python3 analysis/tensor_validation.py
python3 -m unittest discover -s analysis
python3 -m unittest discover -s scripts
```

The first command also checks all 37 files listed in the tested source manifest, so a later change to a tested source requires auditing against the recorded revision.
