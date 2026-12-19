# Can earlier expert selection help a single S4000?

**On CPU we could identify the selected experts earlier while preserving the generated output.** We moved an independent mixing projection after routing in the same layer. This leaves time in which a future reader could start fetching missing weights. The patch changes graph order only. It has no new I/O hook and we have no new S4000 timing result.

[Patch](early-route.patch) · [108 CPU pairs](graph_pairs.csv) · [64 cache simulations](replay.csv) · [Run the checks](#reproduction) · [中文记录](../../docs/zh.md)

The CPU model produced matching outputs and counters in all 96 comparisons with the new order. A second set of 12 checks confirmed that a 2,048-token configuration kept the original order. The live service, router formula, GPU weight placement and long-session KV stayed unchanged.

The [MiniMax announcement](https://www.minimax.io/blog/mflashkv-open) describes a high-concurrency KV capacity problem. In [the paper, sections 5 and 6](https://arxiv.org/html/2612.09588v1), M4 learns to select the final attention blocks two layers early. Its decode GPU also retains KV pages selected near the end of prefill. The [open source MUSA code](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/musa/Makefile) requires mp_31 for native doorbell posting. [Our earlier host check](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/blob/742cf5357d5ff6c83cd3c56ebaa6cd5f9164588c/docs/async-experts.md) found mp_22 and no exposed RDMA device on the S4000.

## Where the reads occurred

I reanalyzed the experimental build from [four first coding turns after 132K](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/blob/742cf5357d5ff6c83cd3c56ebaa6cd5f9164588c/docs/pass-cost.md). The archived build had the older attention selector flag. The counters describe that build. This offline study did not rerun it or establish the impact of the flag.

| Source | Observation | Interpretation |
|---|---|---|
| [Four coding turns](counters.csv) | 37.67 GB of server process reads from first text through finalization | Median 8.62 GB per reply. Includes more than the direct expert path. |
| [Eight long continuations](counters.csv) | 0 bytes in those same intervals | Snapshot restore and prefill excluded. Memory traffic and KV computation still occur. |
| [Expert buffer counters](counters.csv) | 2,097 of 10,463 direct-path reads, or 20.0%, involved a matrix demanded at prefill with an earlier successful read | Counts events, including repeated keys. The earlier successful read could also be in decoding. This is a candidate set for retention. Savings cannot be inferred from this fraction. |
| [Asynchronous reader](counters.csv) | 9,812 completed reads in 8,722 nonempty harvests | The existing engine already overlaps independent work and checks completions. It submits a single descriptor at a time. |

The three streams of counters have different boundaries. In particular, the loader classifies direct operations by execution path, which can include small prompt tails. Do not divide the process byte count by the direct-read count to infer a physical I/O size.

## What to optimize

In [an earlier development trace](layers.csv), 109 five-position verification passes covered 4,360 layer visits. CPU and GPU branch clocks include synchronization. A positive difference indicates the host branch ended later. It does not isolate SSD latency.

| Direct reads in a layer | Host ended later | Median host minus device |
|---|---:|---:|
| 0 | 346 / 2,319 | −805 µs |
| 1–3 | 1,231 / 1,321 | +330 µs |
| 4 or more | 717 / 720 | +1,069.5 µs |

It is worth starting the first useful missing projection early. Waiting for a complete batch of slow reads could eliminate the overlap. A Q2_K projection holds 3,870,720 bytes, exactly 945 pages of 4 KiB. When unaligned the existing reader can request 946 pages. Perfect alignment would remove at most one page of this rounding per projection, about 0.106% of payload. Splitting each large matrix into individual 4 KiB requests would greatly increase the descriptor count.

## Can we retain more useful weights from prefill?

The earlier [S51 implementation](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/blob/742cf5357d5ff6c83cd3c56ebaa6cd5f9164588c/experiments/async-experts/s51-tail.h) already shares a host pool across layers within a request and rewards recent or repeated prefill use. I simulated keeping the most useful items across all prefill layers while each layer's weights are available. A bounded heap favors experts used by multiple prompt positions, then those used nearest the prompt end. It assumes no separate reload to warm the pool. This needs temporary storage for the currently processed layer. It must be charged in an implementation.

In [the routing replay](replay.csv), only the interval-merging trace includes prefill. It contains 55 prompt positions and 51 decode passes. X and Y contain only decode, so neither was given a fabricated prefill. The simulations use 368 slots for expert triplets, equivalent in weight count to 1,104 individual projection frames. The four background sizes are sensitivity assumptions from a fixed nine-task popularity prior. Each comparison with prefill uses the same recorded trace at four assumed residency levels. We did not capture the live residency maps.

| Assumed resident triplets | First pass, arrival → repeated | First five passes | All 51 passes | Sum of busiest-layer misses per pass |
|---:|---:|---:|---:|---:|
| 6,550 | 38 → 30 | 198 → 187 | 1,422 → 1,411 | 145 → 148 |
| 8,200 | 14 → 10 | 101 → 92 | 715 → 713 | 102 → 104 |
| 9,580 | 6 → 6 | 44 → 45 | 355 → 355 | 77 → 76 |
| 10,000 | 5 → 4 | 35 → 36 | 283 → 283 | 67 → 67 |

Against an approximation of the existing policy, the number of misses across the whole reply fell by **0–0.8%**. Even at 8,200 where first-pass misses fell by four, the busiest-layer sum worsened by two. A separate policy that gave busy layers a larger bonus changed 715 misses to 714 at that setting. Prioritizing only unvisited layers in pass one also produced little improvement.

An older, separate [nine-case cache simulation](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/blob/742cf5357d5ff6c83cd3c56ebaa6cd5f9164588c/measurements/async-experts/micro/sim51.csv) gives perspective. At 368 slots the plain recency control (policy 1) had 5,919 misses. The tail-aware policy (11) had 5,791, a 2.2% reduction. Expanding policy 11 to 512 slots reduced misses to 5,097, a further 12.0%. That requires up to 432 additional 946-page projection frames, or 1.56 GiB of host space. In the four hardware periods above the existing headroom guard selected 1,104 frames every time. Preserve the long-context reserve. These figures are separate from the new route replay and cannot predict end-to-end speed.

**Replay controls.** The unit is one distinct layer–expert triplet per forward. The static set is ranked by coverage, forward count, assignment count and ID. All arms use the same keys. `split` and `shared` start empty. The split pool assigns nine slots per layer and distributes eight extra slots over five rotations, reporting means. `seeded` gives shared LRU the most recent prompt selections. `tail` adds the S51-style bonuses. `turn` protects layers still to come in pass one. `arrival` uses layer-major prefill admission with the bonuses. `repeat` keeps the most recent repeated selections ahead of singletons and orders retained items by that priority at handoff. `busy` starts as arrival and adds a bounded bonus to layers with at least two missing triplets. The extra bonus decays on quieter passes. The simulation resolves a layer's hits before eviction and assumes working scratch for that layer. Partial projection hits, true OS page residency, device transfers, side effects of admission, and time are outside this model.

## Engineering proposal

In [the pinned model graph](https://github.com/ggml-org/llama.cpp/blob/1f073164f92910765f9d4bbb1813af7b911f0d12/src/models/deepseek41.cpp#L1177-L1228), the current router input uses `attn_mix.pre`. The separate `ffn_mix.post` and `ffn_mix.comb` outputs only enter the residual update later. The [graph patch](early-route.patch) schedules this independent work after the normal router weights and before the first routed matrix operation. It adds no storage reads. The switch defaults off and limits the experiment to graphs with 1–6 positions and a configured context no greater than 1,024.

| Original graph order | Proposed order for a later I/O experiment |
|---|---|
| Compute mixing tensors → route → expert operations | Route → submit exact missing weights → compute mixing tensors while reads progress → consume ready expert weights |

### What the CPU prototype established

In the six-position test graph the router selection moved from node **81 to 70**. The first expert multiplication remained at node **90**. This moved independent work into the interval between selection and use. Node numbers describe the graph before execution. They do not imply any fixed time saving or earlier availability on MUSA. The [30 distinct graph signatures](graph_order.csv) cover the first layer and widths 1–6.

| Configured window | Scheduling | Greedy pairs | DSpark pairs | Result |
|---:|---|---:|---:|---|
| 1,024 | Requested and active for 1–6 positions | 48 | 48 | All matched |
| 2,048 | Requested, guard retained the original order | 6 | 6 | All matched |

The [paired CPU results](graph_pairs.csv) come from synthetic token sequences with eight random target and draft model combinations. Input lengths were 17, 73, 129, 133, 244 and 517. Each response generated 96 token IDs. The script compared the reported token, text, draft and rollback results to both the switch-off control and the archived CPU reference. The fallback used only the first model pair. We did not run the changed graph on the real 132K conversation. See the [validation record](validation.json) and [independent receipt check](validate_graph.py).

The [historical work estimate](work.csv) covers seven older warm configurations of the same question, each with 13 verification steps. Across those 91 observations the median combined time of the 40 mixing projections and adjacent RMS normalizations was 2.102 ms per pass. These are two measured parts of the branch. They do not measure an overlap gain. In the separate four-question hardware study, hitting 31 tokens/s at the same proposal acceptance required 22.8–32.7 ms less per pass. The hardware profiles differ, so these numbers cannot be subtracted to predict a new speed.

| Historical question | Verification passes | Observed ms per pass | Budget at 31 tokens/s | Reduction needed |
|---|---:|---:|---:|---:|
| Python | 29 | 165.00 | 141.27 | 23.73 |
| Rust | 29 | 170.33 | 141.27 | 29.06 |
| Go | 28 | 169.11 | 146.31 | 22.79 |
| TypeScript | 32 | 160.75 | 128.02 | 32.72 |

For each 128-token reply, the first and last tokens delimit 127 intervals. Divide 127,000 by 31 and then by the measured pass count to obtain the pass budget in milliseconds. The [script](replay.py) computes the [pass budgets](counters.csv) from the archived client timestamps and acceptance counters before rounding. Proposal acceptance can change the number of passes.

For the next hardware experiment, hold the model, attention selector, rollback depth, speculation and cache sizes fixed. Compare the original order, graph change alone and graph change plus earlier I/O. At runtime, use the existing placement decision to identify the experts assigned to the CPU. Reserve resident hits before allocating miss frames. Submit a ready gate or up read promptly, batch any other descriptors already ready, and keep the original fallback on failed or partial submission. Avoid adding a synchronous PCIe copy of the router output. Check actual submission, first usable completion, last dependency and simultaneous CPU/GPU completion timestamps. Compare TTFT, mean and P95 token gaps, output hashes, draft counts and restore-through-two-replies time. Keep long-context routing unchanged.

## Reproduction

The current repository contains the inputs. The [original measurement checkout](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/tree/742cf5357d5ff6c83cd3c56ebaa6cd5f9164588c) pins the data used for this study. Set `REPO` to the absolute path of the project root and run these commands from `experiments/early-route` using Python 3.10 or later. The replay rewrites the four derived CSV tables. The receipt check reads the archived graph outputs without launching a server.

```bash
python replay.py "$REPO"
python -m unittest -q test_replay
python validate_graph.py "$REPO"
```

The CPU probe below rebuilds both graph CSV files and checks the results. First follow the [base CPU profile instructions](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/blob/742cf5357d5ff6c83cd3c56ebaa6cd5f9164588c/experiments/pass-cost/README.md) through installing the CPU overlay into a fresh LF checkout. Set `SRC` and `BUILD` to distinct absolute source and build paths. Apply the patch before compiling all files. The examples assume the compiler and dependencies in the base instructions. On Windows the server path ends in `.exe`.

```bash
git -C "$SRC" -c core.autocrlf=false apply --check "$PWD/early-route.patch"
git -C "$SRC" -c core.autocrlf=false apply "$PWD/early-route.patch"
cmake -S "$SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG" \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$BUILD" --target llama-server -j 4
python check_graph.py "$REPO" "$SRC" "$BUILD/bin/llama-server"
python validate_graph.py "$REPO"
```

The graph check uses generated random weights, a local loopback server, no external inference service, and exact hashes from the public CPU fixture suite. A different compiler or math backend can affect reproducibility. No result here establishes full-model accuracy, storage speed or live throughput.
