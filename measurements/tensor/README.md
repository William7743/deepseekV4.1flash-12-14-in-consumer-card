# What is in this directory?

All measurements here are for one MTT S4000 with the 1214 Q2_K_S GGUF and a BF16 DSpark draft. The earlier service used revision `8f00f94`. The tensor release used [f5d9112](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/tree/f5d911253fd5b9ed80e3e05babf48e95f8eff6d4/tensor). [The manifest](tensor-build-manifest.json) contains SHA-256 checksums of all 35 source and script files in the tested bundle. [The check log](release-numeric.txt) includes exact comparisons and separate scalar tolerance checks.

The additional 6,144-wide split was installed from [97a6cce](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/tree/97a6cce5ff79684b7e778993f73971283411ecc6/tensor). See the [37-file manifest](engram-manifest.json), [numerical tests](engram-numeric.txt) and [runtime checks](installed-checks.json). Run `python3 analysis/installed.py` to verify them from this revision.

## Short and held-out probes

| Capture | Interpretation |
|---|---|
| **live-engram, live-repeat** | Eight requests after installation, then another eight after three held-out tasks on the same service |
| engtest | An in-process 0% versus 80% engram projection placement check, six settling and 16 scored replies |
| eg-long | Coding probe on the optional engram split |
| previous-live | Eight alternating requests on the previous service |
| previous | Ten requests on the instrumented older path |
| gate-pair, projection-chain, projection-chain-local, early-shared, smaller-tile, optimized, full-expert, clean-build | Early branches, useful for attribution on X and Y only |
| compatbench | Earlier GPU/CPU reduction order on Q8, 67% expert share |
| pagebase, exbench, many | Add page hints, resident GPU priority and grouped host dots in sequence |
| wide3 | Same configuration as exbench with three draft candidates |
| tune | One process with six settling requests and 28 comparisons in mirrored order |
| **rc-short** | Ten requests after a full rebuild. Last four read zero bytes |
| **rc-trace** | Same build with a separately instrumented CPU library. Use its last Y reply for step times |
| longbase, longcompat, pagerext, longexclusive, longmany | Three 55→128 code replies for each implementation |
| longtc | Negative control that changed all three long outputs |
| **rc-long, rc-reverse** | Two coding runs with separate server processes |
| fan-long | Optional early advice for the three selected projections, between the two coding checks |

Linux process reads include traffic the kernel attributes to the process. They are different from the number of bytes touched in memory. We kept page cache contents, leading to variable first runs. X and Y are fixed prompts, while the longer probe uses [the interval request](../../scripts/extended.py). The short and long streaming captures require the number of nonempty deltas to agree with usage.

## AIPerf 0.15.0, local AgentX excerpts

The optional engram run [agentx-engram.json](agentx-engram.json) shares the same earlier control. Use [agentx-final.json](agentx-final.json) and [agentx-reverse.json](agentx-reverse.json) together. They share a single optimized run, compared with two independent control runs, one earlier and one later. [agentx-aligned.json](agentx-aligned.json) is the earlier optimized prototype with the same prefill rule. [agentx-compat.json](agentx-compat.json) isolates the first compatible matrix implementation. [agentx-cpu-order.json](agentx-cpu-order.json) and [agentx-many.json](agentx-many.json) are negative controls. Both changed the two measured answers.

[Process counters](agentx-process.csv) span warm-up and the measurement. The timing summary covers the two measured requests only. Each block omits request text, headers and generated content. The validator compares payload digests, text digests, their match flag, prompt/output lengths, cached counts, individual timings, summary means and throughput using the observation window.

## Operator and placement traces

- [steps.csv](steps.csv) and [router.csv](router.csv) are rebuilt from the seven [operator traces](operator-traces/). Each is the final Y response on a separate profile, with 13 steps, 26 proposed and 18 accepted candidates. See the timing code in [the instrument patch](../../tensor/instrument.patch).
- [interval-routes.json.gz](interval-routes.json.gz) is the ordered selection sequence for one code reply. Each pass contains 40 layers with six IDs per token position. All 54 passes matched across three repetitions on each of six coding profiles. We store only the first sequence without server times.
- [ab-grid.csv](ab-grid.csv) compares 12 scheduling variants of the two output projections. Each cell is the median and P95 of 80 calls. Each setting ran in both directions for one to six positions. Variant 0 uses 8-way unrolling and 128 threads. Variants 1–5 use (16,128), (32,128), (8,64), (16,64), (8,256). Variant 6 writes the tail directly. Variants 7–9 coalesce the prefix writes and use the same tail as 0, 1 and 6 respectively. Variants 10 and 11 use (4,64) and (4,128). All used the same per-row reduction order. The three-position improvement from variant 3 was under 1% and the release retains 0.

Run `python3 analysis/tensor_results.py`, `python3 analysis/tensor_trace.py`, `python3 analysis/tensor_placement.py` and `python3 analysis/tensor_validation.py` at the repository root. These checks do not require a GPU.
