# Three overlapping calls with 132K input tokens

**The first complete reply took 2,969.64 seconds. All three replies finished in 3,013.44 seconds, or 50 minutes 13.44 seconds.** These are client times on a single S4000. The second request entered the queue just over three minutes after the first. Even though 132,095 tokens could be reused when its turn came, its client still waited for more than 46 minutes.

## Start with an empty conversation

This is one direct streaming HTTP replay of records 282–284 of the [selected AgentX trace](agent-ttot.md#reproduce-and-check). AIPerf 0.15.0 generated synthetic text from the trace's block IDs. The client requested 28, 63 and 44 tokens with EOS ignored for this fixed-length workload. The [original request digests and client times](../measurements/agent-ttot/ag3long/long-arrival.jsonl) cover all three responses. Returned usage exceeded 131,072 input tokens on every request. All 135 output tokens arrived, each in a separate content event. All three requests ended with SSE `[DONE]` followed by a complete body read. The server recorded no truncation.

| Call | Input → output | Reused | Actual POST offset | TTFT | TTOT | Finished by |
|---|---:|---:|---:|---:|---:|---:|
| 282 | 132,099 → 28 | 0 | 0.00 s | 2,958.44 s | 2,969.64 s | 2,969.64 s |
| 283 | 132,227 → 63 | 132,095 | 185.11 s | 2,799.58 s | 2,813.32 s | 2,998.44 s |
| 284 | 132,227 → 44 | 132,159 | 186.17 s | 2,820.25 s | 2,827.27 s | 3,013.44 s |

The intended offsets were 0, 185.004 and 186.162 seconds. TTFT and TTOT each start at the individual POST. The final column uses one common clock starting with call 282. The three waits overlap. The duration of the session is the maximum of the last column.

## Separate queueing from computation

We extracted [slot dispatch and release events](../measurements/agent-ttot/ag3long/events.jsonl) from the server's monotonic log. The extra delay before dispatch is the difference between the server's dispatch offset and the client's POST offset, both relative to the first request. It includes any change in parsing or transport overhead. The residual between these estimates plus slot time and the client measurements was under 0.27 seconds per request.

| Call | Extra time before dispatch | Slot occupied | Model prefill | Model decode | Client decode |
|---|---:|---:|---:|---:|---:|
| 282 | 0.00 s by definition | 2,969.37 s | 2,958.17 s | 11.19 s | 2.41 tokens/s |
| 283 | 2,784.26 s | 28.80 s | 15.06 s | 13.73 s | 4.51 tokens/s |
| 284 | 2,812.00 s | 15.00 s | 7.98 s | 7.01 s | 6.13 tokens/s |

For this replay, **98.2% of the entire window went to the first prefill**. The first prompt averaged 44.66 input tokens/s. Client decode counts the intervals between the first and last content events. The three clients waited through a single active slot. Each second saved during the first prefill can therefore help all three clients. Reducing just the last two generations to zero time would save at most 20.74 seconds of model time.

This run used a new process with no reusable slot state. The OS page cache was left intact. The process read 525.49 GB from storage during the three calls. [Twenty-second samples](../measurements/agent-ttot/ag3long/stats.jsonl) recorded no extra cgroup OOM kills and a maximum process RSS of 95.67 GiB, including file mappings. The prefill progress log showed 16,385 tokens at 326.85 s, 65,537 at 1,376.38 s and 131,073 at 2,914.49 s. A separately timed slot save after the replies produced 457,320,868 bytes for 132,270 positions. That file stays private.

## Reproduce the measurement

Use the [integrated prefill launcher](../experiments/agent/README.md#serve-and-compare). The wide profile has 56 initial expert entries per layer, 3,450 available slots and a 54% assignment target. This trial used four context checkpoints, a 64-token tail, a logical batch of 16,384, a physical batch of 512 and the GPU indexer with its periodic trace flag. It kept the original [six target shards and mixed-format draft](agent-workflows.md#which-draft-is-used), a two-token proposal cap and a context limit of 1,048,576. The limit is a configuration value. The lengths above are verified from completed streams.

```bash
python3 scripts/agentx_session.py --server-pid "$PID" --case cases/long.private.jsonl \
    --timing arrival --out long-arrival.jsonl
python3 scripts/agentx_events.py "$SERVER_LOG" events.jsonl
python3 analysis/agent_long.py
python3 -m unittest discover -s analysis
```

The first two commands produce new records in the working directory. The last two check the published records. For sampling, run `scripts/agentx_sample.py` in another shell with the PID, server log, result path and a new output path. The first process had no intervening client requests. The log filter assumes this order.

[Resuming a saved conversation](continuation.md) exercises a different condition. [Tool workflow checks](agent-workflows.md) cover task validity, which a fixed-length synthetic trace cannot determine.
