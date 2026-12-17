# The first coding reply after 132K tokens

**Median decode speed increased from 7.94 to 16.89 tokens/s on twelve held-out questions. None reached 31 tokens/s.** The minimum rose from 6.08 to 15.50. The fastest response reached 19.71. Every coding task completed faster on the selected profile. The two cases that were also the very first coding request of a fresh process improved from 6.08 to 18.19 and from 6.40 to 19.71 tokens/s.

[Build and rerun](../experiments/first-use/README.md) · [Inspect the recorded streams](../measurements/first-use/README.md) · [Recompute from JSON](../analysis/first_report.py) · [Previous adaptive release](adaptive.md)

![Per-question comparison of decoding and full response times](first-use.png)

## What the user saw

One MTT S4000, 48 GiB VRAM, 100 GiB host memory limit, 14 CPU workers, one active slot. Both systems used the same six 1214 Q2_K_S shards, DSpark draft, 1,048,576-token configured window and 2 GiB RAM prompt cache. The baseline was the [previous release](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/tree/0bc7fdb54f59bd9b2487d89238a52ad42b208ff0). The held-out run used no operator profiler or residency scanner.

| Coding metric | Adaptive reference | Balanced placement |
|---|---:|---:|
| Median decode rate | 7.94 tokens/s | **16.89 tokens/s** |
| Minimum / maximum | 6.08 / 9.80 | 15.50 / 19.71 |
| Median of request-mean output intervals | 125.91 ms | 59.22 ms |
| P95 gap between text arrivals | 562.76 ms | **222.25 ms** |
| Median time to first text | 12.51 s | **5.76 s** |
| Median complete HTTP response | 31.64 s | **13.34 s** |
| Median server reads after first text, including finalization | 19.06 GB | 8.50 GB |
| Total HTTP time for the twelve coding replies | 419.74 s | 169.34 s |
| At least 31 tokens/s | 0 / 12 | 0 / 12 |

For each answer, the client divided 127 intervals by the seconds between the first and last nonempty content events. The median rate and median interval are calculated separately. P95 pools 1,524 adjacent gaps per system. Speculative verification can release several tokens together. A mean spacing near 59 ms still allows pauses over 200 ms. Full time starts before the HTTP request and ends after the body is read.

### Did returning to the long conversation get slower?

The median of the 24 long response rates moved from **12.23 to 12.27 tokens/s**. Median time for a full two-request return, including the explicit slot restore, decreased from **11.79 to 11.45 seconds**. The smallest subgroup, two returns with 132,159 cached tokens, lost 0.024 tokens/s in decode while completing 9.51 seconds sooner. This small experiment does not establish that every long-context workload will maintain speed.

| Long continuation | Prompt tokens reused | Pairs | Decode rate, tokens/s | Time to first text, s | Complete response, s |
|---|---:|---:|---:|---:|---:|
| First | 132,159 | 2 | 12.663 → 12.639 | 12.973 → 3.451 | 17.877 → 8.365 |
| First | 132,223 | 10 | 12.312 → 12.574 | 1.146 → 1.065 | 6.197 → 5.988 |
| Second | 132,223 | 12 | 12.154 → 12.202 | 1.305 → 1.305 | 4.848 → 4.833 |

The first and second returns each had 132,227 input tokens. The two continuations generated 63 and 44 tokens. Server reads during these 24 HTTP responses decreased from 49.13 GB to 20 KiB, excluding snapshot I/O. The different reuse lengths leave either 68 or four input tokens to process. These are cached continuations. No full-window million-token performance claim follows.

## How the comparison was kept separate from development

Nine small development questions supplied placement statistics. Three other development questions were used to compare changes. We then [locked the protocol](../measurements/first-use/heldout/plan.json) and recorded [server and client hashes](../measurements/first-use/heldout/lock.json) before transferring the evaluation payloads. The held-out data consists of twelve independently defined coding requests with 57–248 input tokens, no cached prompt tokens and 128 actual output tokens each. Generation used temperature zero, seed 42 and a cap of 128, with natural termination allowed.

Four fresh server processes ran in the following order. Each saw only three long pairs before the first coding task. Then it alternated one previously unseen coding task with another long pair, six times. Each long pair restored the same 132,270-token saved conversation and submitted two archived AgentX continuation bodies to the actual server. The separate HTTP client used SSE timestamps and server token usage. Coverage is limited to the two archived continuations.

1. [Group A reference](../measurements/first-use/heldout/a-control/exposure.jsonl)
2. [Group A candidate](../measurements/first-use/heldout/a-candidate/exposure.jsonl)
3. [Group B candidate](../measurements/first-use/heldout/b-candidate/exposure.jsonl)
4. [Group B reference](../measurements/first-use/heldout/b-control/exposure.jsonl)

All 12 coding pairs and 24 long continuation pairs matched the request and output digests, actual lengths, cache reuse, event counts and draft counters. This establishes repeatability for these requests. Correctness of the generated programs was outside this performance test. The server did not precompute any held-out responses. We did not flush the host filesystem cache between processes. Reversing the order in group B reduces the chance of attributing a warm storage cache to the code change. The results describe one machine and one long-session fixture, with one measured answer per question per system.

The [familiar Python example](../measurements/first-use/blended/familiar.jsonl) remained a different case. Its three measured post-learning returns reached 21.51, 21.36 and 21.24 tokens/s. The median for those returns was 21.45 tokens/s on the reference and 21.36 on the new configuration. Median first-text wait increased from 2.61 to 3.35 seconds. A separate learning transition also cost 5.17 seconds inside a coding request. We retained these costs in the logs.

## Where the waiting time went

At a cold switch the model may need weights that the previous conversation never used. In one earlier [metered example](../measurements/first-use/meter/pulse.jsonl), the first reply read more than 13 GB after its first text. The same task eventually generated 25.55 tokens/s with no measured reads. Replaying an identical coding problem can therefore conceal the cost that matters to a new user.

The selected policy changes four parts of the request.

1. **Load a coding prior before accepting requests.** Nine independent development cases contributed 332 verification passes. The [table](../measurements/first-use/micro/prior.csv) contains counts per layer and expert. It has no answers or per-position route sequences. At startup 2,730 expert triplets enter VRAM and 720 positions remain available for the live workload. A triplet contains the gate, up and down matrices. A fresh process has yet to see any evaluation question.
2. **Limit changes at the handoff.** After observing the long workload, keep the useful GPU assignments and allow 54 expert groups that may also require the CPU's tiled path. Allocate the host budget to the long return and recurrent short weights first. On the [development switch](../measurements/first-use/blended/events.txt), only 219 GPU positions changed. The initial joint plan took 1.83 seconds and is charged to the first coding request. The startup upload and initialization of the prior took a separate 2.15 seconds in this run.
3. **Start computation when a matrix is ready.** Check host residency and use bounded, aligned direct reads for missing matrices. Individual gate and up projections become eligible as their reads finish. The down weights can arrive while those projections run. An unreadable direct-I/O path falls back to the immutable GGUF mapping. At most 1,104 temporary projections fit in the ring, roughly 3.98 GiB at full occupancy. It is released at request completion. The ring stores weights only.
4. **Keep room for the long return.** Look for missing long-workload experts and shared dense pages. A repeated short task can trigger a new plan after two similar observations. Protect the long groups and the repeated task's decode groups before admitting optional prefill rows. The 6,100-group target only limits optional population. In one run 6,788 groups were mandatory and 363 prefill-only groups were left to stream.

The code keeps the existing single-position CPU reduction. For multiple active positions, the packed 2-bit values multiplied by the shared 4-bit scale still fit in a byte. VNNI uses that product across the active positions. The [integrated comparison](../measurements/first-use/micro/vnni-integrated.txt) covered 24 combinations of dimensions, alignment and active positions. On the device, smaller blocks are used for selected short Q8 projections. The Q2 down kernel collects lane-zero results into contiguous stores. [Q2](../measurements/first-use/micro/coal2.txt) and [Q8](../measurements/first-use/micro/coal8.txt) checks found no numerical differences on the tested inputs. The Q8 store-only experiment did not justify a change.

### How much can storage reads overlap computation?

A separate, instrumented comparison ran the same three development tasks in four blocks. A barrier and a ready queue were tested in the order barrier, queue, queue, barrier. This process began with a different coding task and long traffic. The trial isolates scheduling behavior.

| Gate and up scheduling | Time in direct reads per reply | Intersection with CPU dot products | Overlap fraction | Pooled coding rate |
|---|---:|---:|---:|---:|
| Wait for the full selected set | 1.331 s | 0.000 s | 0% | 15.12 tokens/s |
| Start individual projections when ready | 1.248 s | 0.745 s | 59.7% | 16.51 tokens/s |

Across six replies per mode, the mean first-to-last text interval fell from 8.400 to 7.691 seconds. The [observer](../analysis/overlap.py) merges overlapping read intervals across workers and merges compute intervals separately within each complete layer. It then intersects the two sets. This measures overlap of read calls and CPU computations. An overlap percentage cannot be converted directly into a speedup. These were local storage reads on one card. In [Ring Attention](https://arxiv.org/abs/2310.01889), the analogous scheduling idea is to transfer the next KV block between sequence partitions during current-block attention. The work being transferred is different.

### What XPool suggests for one S4000

[XPool](https://arxiv.org/html/2612.05921v2) gives each main KV entry one steady-state home in the host or accelerator tier. It schedules transfers around available work, including MoE execution on layers that can reuse a selection. The paper reports aggregate node throughput at maximum sustained concurrency on eight GPUs. A 42–62.6% node throughput gain over its own GPU-only baseline does not predict the change in single-user token spacing here.

This server keeps main KV on the CPU. Four sparse-index histories have GPU copies and exact host images for validation. We counted 331,264 rows of 128 FP16 values, 80.875 MiB of index data and 84 MiB of allocated history per tier. The model's resident GPU expert bank alone holds 37.31 GiB. We first removed GPU indexing, then tested the single-residence idea on expert weights.

| Diagnostic | Index allocation on GPU | GPU experts also present in host file cache, GiB | First code, tokens/s | First text, s | Long 1 / Long 2, tokens/s |
|---|---:|---:|---:|---:|---:|
| [GPU index, original layout](../measurements/first-use/tier-gpu/tiers.csv) | 84 MiB | 2.949 | 17.21 | 4.80 | 12.62 / 12.10 |
| [CPU index, same layout](../measurements/first-use/tier-cpu/tiers.csv) | 0 | 2.949 | 17.20 | 4.88 | 11.85 / 11.53 |
| [GPU index, distinct assignments](../measurements/first-use/tier-distinct/tiers.csv) | 84 MiB | 0.000 | 17.29 | 6.07 | 12.59 / 12.21 |
| [GPU index, 54 shared groups](../measurements/first-use/tier-mix/tiers.csv) | 84 MiB | 0.583 | 17.41 | 5.69 | 12.68 / 12.28 |
| [GPU index, earlier exchanges](../measurements/first-use/tier-early/tiers.csv) | 84 MiB | 0.000 | 16.82 | 7.25 | 12.64 / 12.08 |

Each row is one development process. The first coding response here is d01. Each long column is the median of three returns at that position. [Raw measurements](../measurements/first-use/README.md) distinguish 132,159 from 132,223 cached tokens. The host number counts resident 4 KiB interior pages of the GPU-resident source matrices at first-code finalization. It excludes edge pages, temporary staging and all other tensors. Removing all measured duplication saved pages but required extra work at the switch. Moving exchanges earlier reduced the number of changes at handoff from 273 to 67, yet the first reply still took longer to start. Retaining 54 shared groups was a compromise between capacity and transfer cost. Small rate differences in this screen need repetition.

The memory scanner adds about 0.2–0.3 seconds at finalization. It was disabled for the held-out runs. This is a local experiment inspired by XPool. It covers neither a disaggregated service nor cross-GPU KV transfers.

### Why 31 tokens/s remains difficult

In the [operator trace](../measurements/first-use/port/meter.csv) for the d09 repair task, 128 output tokens required 45 target verifications. With 127 measured intervals the budget at 31 tokens/s is 4.097 s, or 91.04 ms per verification. We observed 212.90 ms per cycle. The target accounted for 180.56 ms including 79.06 ms of routed projections. The draft took another 24.74 ms. Subtracting the full routed interval still leaves 133.83 ms per cycle if all other work stays fixed. This counterfactual explains why optimizing only expert transfers is insufficient for that trace. It applies to that measured schedule only.

Increasing the proposal cap to five changed the [d09 answer](../measurements/first-use/wide/exposure.jsonl). The selected build retains four proposals for short requests and two for long ones. A greedy suffix lookup matched one block in the development screen. Spreading 15 workers reduced both coding and long rates. A 3,600-slot attempt failed while attaching a later dense projection. The service retains 3,450 slots. These trials are kept separate from the selected results.

## After selection

The [deployed profile check](../measurements/first-use/live/exposure.jsonl) used the three development questions after the held-out comparison. The selected service produced 16.80, 17.87 and 13.35 tokens/s. We restored the original 132,270-token slot and compared all 457,320,868 saved bytes with the pre-test copy. The previous launch profile remains available. The selected GPU library was also rebuilt from a fresh source tree and matched the measured binary byte for byte.

Run `python3 analysis/first_report.py` for the main report. `python3 analysis/first_figure.py docs/first-use.png` regenerates the figure with Matplotlib.
