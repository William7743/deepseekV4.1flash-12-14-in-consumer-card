# What delayed the tool replies on the S4000?

The largest timed category in each of three [Moore Threads muPTI captures](../measurements/agent-ttot/tools/mupti/) was the group of routed expert operations. For the 86-line task these operators took **44.58 seconds** and three attention projections took **18.05 seconds**. The model correctly called the function and returned the distinct artifact and error code for each of two branches. These measurements point to the parts of prompt processing worth optimizing. They include tracing overhead and concurrent compilation.

## From agent request to complete response

We used the same [wide prefill configuration](agent-arrivals.md#reproduce-the-measurement) and a single server process on loopback, with a two-token DSpark draft cap. We timed each HTTP request to the end of the response body. Each tool task consists of three serial requests. The last two are independent continuations of the first call with different tool observations. They include the cost of client work between requests in the total elapsed time.

| Capture | Measured sequence | Client elapsed | Host graphs | Routed experts | Q-B, output A and B | Attention | Device intervals |
|---|---|---:|---:|---:|---:|---:|---:|
| [13](../measurements/agent-ttot/tools/mupti/13.csv) | Two 132,227-token continuations | 42.91 s | 41.38 s | 19.67 s | 5.29 s | 3.66 s | 1.86 s |
| [14](../measurements/agent-ttot/tools/mupti/14.csv) | Four log rows, two receipts | 57.48 s | 55.02 s | 37.64 s | 7.42 s | 2.39 s | 1.67 s |
| [15](../measurements/agent-ttot/tools/mupti/15.csv) | 86 log rows, two receipts | 89.74 s | 87.30 s | 44.58 s | 18.05 s | 6.61 s | 3.06 s |

The host spans enclose the worker barriers, page faults, data transfers and waits inside the corresponding operations. A fused gate and up operation is charged to the gate node once. Device intervals are the union of recorded kernels and copy activities beginning within each graph, clipped to its end. They overlap CPU work. Adding them to the host time would double count part of the timeline. These capture lengths do not measure peak hardware utilization. The record counts were [92,335, 50,378 and 58,841](../measurements/agent-ttot/tools/mupti/status.txt), with zero drops and zero activity errors.

### What changed when we repeated the same calls?

The first untraced [long continuation pair](../measurements/agent-ttot/tools/mupti/fresh.jsonl) took 75.71 s. The next pair used the same local snapshot and read 18.97 GB instead of 80.85 GB. Each call reused 132,159 prompt tokens. **Both text digests changed** between these runs and both differed from [the original arrival session](agent-arrivals.md). Snapshot restores took 0.72 s and 2.04 s respectively, outside the two windows. The first captured 64-position graph took 8.95 s, including 4.55 s in routed experts. The 42.91 s pair is diagnostic only.

For the [86-row task](../measurements/agent-ttot/tools/mupti/tool86.jsonl), the three HTTP durations were 77.63, 7.83 and 4.27 seconds. An immediate [repeat after disabling collection](../measurements/agent-ttot/tools/mupti/tool86-repeat.jsonl) completed the task in 10.93 s with identical normalized reply digests. The first prompt reused 1,676 of its 1,680 tokens on repeat and zero on the initial call. The differences in cache state and profiling prevent a kernel speed comparison.

### Did the agent finish the edit?

**No.** The [first-use service](../measurements/agent-ttot/tools/first-use/edit32.jsonl) and a [grouped expert verification run](../measurements/agent-ttot/tools/verify-wide/edit.jsonl) both requested the file a second time. The template contained the file and reported 973 input tokens on the second request, including 569 reused tokens. On each build, the normalized reply digest matched the first read. Both stopped at the first invalid action. We retain these records outside the speed comparisons. The grouped verification run separately passed the [four-row](../measurements/agent-ttot/tools/verify-wide/short.jsonl) and [86-row](../measurements/agent-ttot/tools/verify-wide/mid.jsonl) tasks.

The [edit client](../scripts/agentx_loop.py) can return the original file text, a structured observation with status and tool name, or a progress report listing completed operations and the next step. Every mode keeps the initial request, required edit, available tools and pass conditions. A change to the feedback is a change to the agent protocol. Compare performance only within the same protocol and with matching request digests, responses and token counts.

## Reproduce the checks

Follow the [capture instructions](../experiments/mupti/README.md) and the [local tool workflow](agent-workflows.md). Use an independent test server. After the initial long continuation pair, restore the same snapshot again. Select 13 for both tail calls, 14 for all three four-row calls, then 15 for the three 86-row calls. Change the control file to zero before the final repeat to flush the last activity buffer at the next graph boundary. The full trace files stay on the operator's private system.

```bash
python3 experiments/mupti/agent_frames.py "$TRACE_DIR/run-13" 13.csv
python3 analysis/agent_tool_trace.py
python3 analysis/agent_tools.py measurements/agent-ttot/tools/verify-wide/*.jsonl
python3 scripts/agentx_loop.py --server-pid "$PID" --feedback structured --out structured.jsonl
```

The first command produces one summary from raw markers. The next two commands audit the published measurements. The last one runs a new test. For paired timings, pass `--compare` and two files to the [stream verifier](../analysis/agent_tools.py). It rejects incompatible runs and reports the time spent before failure separately from task completions.
