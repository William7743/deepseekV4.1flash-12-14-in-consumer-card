# When does the agent receive the whole reply?

A tool loop can issue another request while the first one is still decoding. This experiment times each call from the client starting the HTTP request to the client reading the entire response after the SSE `[DONE]` event. **TTOT includes queueing, prompt processing and all generated tokens.** The session ends when the last response finishes. We report that interval once, since adding overlapping TTOTs would double-count time.

## Replay the same two overlapping calls

We read the three saved request bodies from the [earlier AgentX run](agentx-matched.md), checked their digests, then used [a loopback client](../scripts/agentx_pair.py) with one connection per request. This is a direct HTTP replay of AIPerf-generated inputs. It keeps the same 54 ms arrival gap, greedy decoding, one slot and a maximum of two DSpark proposals. Both targets use the original six Q2_K_S files and the same BF16-labelled DSpark file. The 462 → 1 warm-up is timed separately. Each measured window has 399 → 25 and 399 → 24 tokens. All 24 output hashes across the two wide configurations match the [archived responses](../measurements/tensor/agentx-engram.json), including warm-ups.

| State and build | First TTFT | First TTOT | Second TTFT | Second TTOT | Pair elapsed | Reads during pair |
|---|---:|---:|---:|---:|---:|---:|
| New process, wide Engram | 24.468 s | 35.553 s | 35.795 s | 37.578 s | 37.633 s | 44.43 GB |
| New process, wide Engram + decode changes | 27.005 s | 35.905 s | 36.126 s | 37.757 s | 37.811 s | 46.55 GB |
| Repeated, wide Engram | 0.484 s | 2.381 s | 2.532 s | 4.350 s | 4.405 s | 0 GB |
| Repeated, wide Engram + decode changes | 0.830 s | 2.465 s | 2.572 s | 4.106 s | 4.161 s | 0 GB |

The two new processes reused 1 and 395 prompt tokens. The repeated windows reused 395 on both requests. Each repeated cell is the median of three observations. The pair median fell by 5.5% on repeats and rose slightly in the first window. First-call TTOT increased in both comparisons. Page cache state was uncontrolled, one repeated series overlapped a metadata scan and each configuration had only one process start. We need more evidence for a general improvement. Reads are deltas of the server's Linux `read_bytes` counter. Zero means no storage reads were charged during that interval.

The general [decode release](decode-release.md) uses a different prefill policy. Two attempts with that policy changed both measured output hashes. We keep those [records](../measurements/agent-ttot/standard/) separate. All timings include the physical time spent generating the answer. No saved answer is returned by the client.

## Trace the prompt and the first tool results

We aligned host graphs with [Moore Threads muPTI activities](../experiments/mupti/README.md). Captures 10, 11 and 12 contain 41,367, 56,792 and 116,393 valid events. The last two recorded zero drops and zero errors. A compiler was active during 11 and 12. We use these captures to choose the next kernel to inspect, and exclude them from timing comparisons.

| Capture and host graph numbers | Host graph time | Expert gate, up and down | Attention | Query B, output A and B | Device intervals |
|---|---:|---:|---:|---:|---:|
| [10](../measurements/mupti/agent-10.csv), 1, different text | 22.132 s | 14.849 s | 1.501 s | 3.034 s | 0.157 s |
| [11](../measurements/mupti/agent-11.csv), 1, wide | 33.032 s | 21.199 s | 1.681 s | 5.184 s | 1.156 s |
| [12](../measurements/mupti/agent-12.csv), 1 and 2 | 38.198 s | 18.611 s | 4.368 s | 7.762 s | 1.125 s |
| 12, 3 and 5 | 57.222 s | 24.376 s | 12.700 s | 10.265 s | 1.317 s |
| 12, 47, second call | 13.565 s | 5.646 s | 4.381 s | 1.791 s | 0.253 s |
| 12, 137 and 139, third call | 12.828 s | 4.033 s | 5.147 s | 1.891 s | 0.257 s |

Host node spans include waiting and data movement. Device time is the union of activity intervals starting inside each graph, clipped at graph end. It can overlap the host intervals. The earlier graphs in 12 compute fewer layers for intermediate positions. A change in graph duration alone cannot isolate the cost of context length.

Capture 12 uses the final 2,048 source tokens of a longer trace and retains two 2,176-token follow-ups. The formatted prompts have 2,052, 2,180 and 2,180 tokens. The two follow-ups share 2,115 tokens. They initially reused 2,048 each. A second pass over the tail reused 2,115, but its first reply changed. This observation motivates checkpoint placement experiments. It is excluded from same-answer speedups.

## Reproduce and check

Use the [AgentX setup](agentx.md) to create local AIPerf data. Keep the export and all materialized requests private. The [WEKA trace](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/tree/23f152f6f0f9399a85901b89a6458def0ef16729) supplies lengths, arrival times and block IDs. AIPerf 0.15.0 generates synthetic text. This measures reuse and scheduling, with no assessment of tool accuracy. The long case uses zero-based indices 282–284 of one trace. Its source lengths are 132,096, 132,224 and 132,224. Only server usage after a complete stream can verify context length.

```sh
python3 scripts/agentx_pair.py --server-pid "$PID" --raw "$EXPORT" --out first.jsonl
python3 scripts/agentx_long_inputs.py --trace "$WEKA_ZST" --tokenizer "$TOKENIZER" --out cases
python3 scripts/agentx_session.py --server-pid "$PID" --case cases/long.private.jsonl --timing inspect
python3 scripts/agentx_session.py --server-pid "$PID" --case cases/long.private.jsonl --timing arrival --out arrival.jsonl
python3 experiments/mupti/agent_frames.py "$CAPTURE_PREFIX" graphs.csv
python3 analysis/agent_ttot.py
python3 -m unittest discover -s analysis
```

For a short engineering test, use `cases/2048.private.jsonl` with `--timing serial`. Serial mode starts each request after the previous body drains. Arrival mode preserves the original issue times. The [measurement files](../measurements/agent-ttot/) contain counts, relative times and hashes only.

[First prefill and queueing for all three 132K requests](agent-arrivals.md)
