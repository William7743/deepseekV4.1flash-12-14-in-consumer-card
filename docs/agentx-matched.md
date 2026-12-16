# Match the payload before comparing AgentX replays

**We found no consistent improvement in AgentX inter-token latency.** In the first deterministic comparison the hybrid build increased mean ITL from 450.12 to 459.91 ms. In the [repeat](#repeat-with-the-lifecycle-fix) it decreased mean ITL from 499.53 to 424.27 ms. The hybrid build returned first tokens sooner on average and finished the measured phase sooner in both pairs.

## What we held constant

Each run starts a new server process on the same loopback port. The comparison uses one S4000, the pinned DeepSeek V4.1 Flash 1214 target and DSpark draft, a two-token draft cap, one execution slot, one AIPerf 0.15.0 replay lane and two [WEKA excerpts](agentx.md). A separate idle service remained in memory. The warm-up used one request with 462 input tokens and one output token. The measured session contains two overlapping requests.

| Measured request | Input tokens | Output tokens | Prefix cache read | Target arrival offset |
|---|---:|---:|---:|---:|
| First | 399 | 25 | 1 | 0 ms |
| Second | 399 | 24 | 395 | 54 ms |

The trace describes 384 input tokens before synthesis and chat formatting. The values in the table come from server usage. The 30-second duration limits dispatch. The requests in flight can finish afterward. The second request's TTFT includes queue time behind the first one.

## Results

We used the server defaults first, running `bridge` then `hybrid-wide`. A second pair explicitly sent `temperature=0.0` and `seed=42`, with `hybrid-wide` first. The second pair changes **both order and sampling**. The comparison of interest is between servers **within** each pair.

| Metric | Defaults, bridge | Defaults, hybrid | Greedy, bridge | Greedy, hybrid |
|---|---:|---:|---:|---:|
| First ITL, ms | 935.55 | 930.47 | 778.47 | 776.50 |
| Second ITL, ms | 519.23 | 369.78 | 121.77 | 143.31 |
| Mean request ITL, ms | 727.39 | 650.13 | 450.12 | 459.91 |
| Mean TTFT, s | 112.76 | 97.99 | 111.75 | 96.24 |
| Measured phase, s | 136.15 | 118.01 | 124.10 | 109.36 |
| Output tokens/s during phase | 0.360 | 0.415 | 0.395 | 0.448 |
| Process storage reads, GB | 284.90 | 294.40 | 292.11 | 272.21 |
| Request errors | 0 | 0 | 0 | 0 |

[Default sampling records](../measurements/agentx-matched-defaults.json) and [greedy records](../measurements/agentx-matched-greedy.json) include per-request timing, usage and hashes. Process storage reads use the change in Linux `/proc/<server-pid>/io` `read_bytes` from immediately before the client launch to immediately after the client exited, **including warm-up**. The host page cache was uncontrolled. Phase duration, output rate and average latencies exclude warm-up.

![Per-request wait for the first token and remaining stream, greedy first pair](AgentX-wait.png)

The three request hashes in each pair matched. Under server defaults, both measured response hashes differed and the draft acceptance counts also differed. Under greedy sampling, the three response hashes matched. This checks two token streams and one warm-up. AIPerf uses synthetic content, so these are performance diagnostics with no semantic quality score.

The hybrid build used in the first two pairs returned all responses successfully and faulted later during process teardown. Server exit and client completion must be checked separately. See the [lifecycle notes](hybrid.md) for the affected revision.

## Repeat with the lifecycle fix

The next run used the same greedy settings and the same reference ID, with the bridge first. We verified all three canonical request hashes and generated-text hashes against the first greedy pair. Both AIPerf processes and both servers returned exit status zero. See [the repeated pair](../measurements/agentx-matched-repeat.json).

| Repeat | Bridge | Hybrid-wide |
|---|---:|---:|
| First ITL, ms | 881.38 | 712.46 |
| Second ITL, ms | 117.68 | 136.07 |
| Mean request ITL, ms | 499.53 | 424.27 |
| Mean TTFT, s | 109.22 | 99.29 |
| Measured phase, s | 122.73 | 111.42 |
| Output tokens/s during phase | 0.399 | 0.440 |
| Process storage reads including warm-up, GB | 281.76 | 266.37 |

In both greedy pairs the hybrid run finished earlier and the second request streamed more slowly. **The direction of the overall ITL change reversed.** The cache state, process read volume and run order differed. A single pooled percentage would hide that variation. A broader claim requires independent sessions and more repetitions.

To repeat the comparison after step 4 below, retain the same REFERENCE_JSON. Restart into `bridge` and run with `GREEDY=1 OUT=results/repeat-b`, then restart into `hybrid-wide` and use `GREEDY=1 OUT=results/repeat-h`. Pass the two new directories to the comparison script.

## Why seed 42 alone was insufficient

AIPerf's replay RNG and the model sampler have different controls. In the installed 0.15.0 code, [the single-run constructor](https://github.com/ai-dynamo/aiperf/blob/v0.15.0/src/aiperf/cli_runner/__init__.py) gives each single-run benchmark a fresh ID. The first-turn prefix in [the cache-bust implementation](https://github.com/ai-dynamo/aiperf/blob/v0.15.0/src/aiperf/timing/strategies/cache_bust.py) uses a digest of that ID, the recycle pass, trajectory index and trace ID. A different digest can tokenize to a different length. In an early run, both measured prompts had 397 tokens, compared with 399 previously. We excluded that run. Substituting the earlier markers into the same synthetic text and tokenizing it reproduced the two-token difference.

The [local diagnostic wrapper](../scripts/pin_run.py) supplies one reference ID at the CLI's single-run constructor. It uses a private Python interface specific to 0.15.0. It leaves installed packages unchanged. Use independent servers, restart the tested service between runs and keep separate artifact directories. Reusing an identifier against a shared warm server could contaminate prefix reuse.

## Reproduce with a fresh server for every line

First [build the hybrid extension](hybrid.md), activate AIPerf 0.15.0 and export `TOKENIZER` and `PAIRS` as in [the original recipe](agentx.md). The first run creates a fresh reference ID. The following three reuse that ID. Run the indicated server profile in a separate terminal before each invocation. Wait for health, then run the corresponding client command. Restart after each run.

```bash
export PYTHONHASHSEED=0 CAPTURE=1 PORT=18082
# 1. Start the bridge server with PORT=18082.
OUT=results/default-b bash scripts/agentx.sh
export REFERENCE_JSON="$PWD/results/default-b/profile_export_aiperf.json"
# 2. Start a fresh hybrid-wide server.
OUT=results/default-h bash scripts/agentx.sh
# 3. Start another fresh hybrid-wide server.
GREEDY=1 OUT=results/greedy-h bash scripts/agentx.sh
# 4. Start a fresh bridge server.
GREEDY=1 OUT=results/greedy-b bash scripts/agentx.sh
python scripts/compare_agentx.py results/default-b results/default-h
python scripts/compare_agentx.py results/greedy-b results/greedy-h
```

The raw export contains request bodies, response text and headers. Keep it local. The [comparison script](../scripts/compare_agentx.py) joins requests by phase, trace and index. It hashes canonical JSON payloads with sorted object keys, checks token usage against the SSE stream, and validates the aggregate metrics against the measured records. Generated-content hashes are computed from text deltas. Different new reference IDs can change the input length, so compare the two fresh runs to each other.

The excerpts, fixed benchmark ID and overrides are local diagnostics. These results do not qualify for the InferenceX leaderboard and do not measure a full-length AgentX run.
