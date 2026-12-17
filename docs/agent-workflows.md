# Timing a tool loop from the client

The [AgentX replay](agent-ttot.md) uses generated text and fixed output lengths. To check whether the agent can still complete a job after a change to context handling, we also send tool definitions, parse streamed calls and return a result to the model. Both clients below connect to loopback. The model decides when to stop. They use temperature zero, seed 42 and automatic tool choice.

## What changes between turns

- The [build log task](../scripts/agentx_tools.py) places one release candidate near 47% of a log. The model must call the declared function once with its exact identifier. We return two different receipts to the same assistant message in separate requests. The two answers must contain the correct artifact and error code for the corresponding branch. Only surrounding whitespace is ignored.
- The [coding task](../scripts/agentx_loop.py) grows the conversation over four replies. The model requests a configuration file, replaces one line, runs a check and reports the receipt. The harness checks the action sequence and every argument. It uses a generated file in memory. No model output is passed to a command interpreter or used to access a file.
- Neither task retries failures silently. An unexpected finish reason, duplicate call, wrong argument, malformed stream or incorrect answer fails the run. The row for a semantic failure is retained. Only complete successful sequences qualify for the performance comparison.

The build log with 8,690 records produced 131,103 tokens using the active template and tokenizer. This is a sizing check. The client's minimum applies to actual server usage on every reply. For the coding task the first prompt is short. Its optional minimum applies from the second prompt, after the tool returns the file.

```bash
python3 scripts/agentx_tools.py --inspect --rows 8690 --min-input 131072
python3 scripts/agentx_tools.py --server-pid "$PID" --rows 86 --out small.jsonl
python3 scripts/agentx_tools.py --server-pid "$PID" --rows 8690 --min-input 131072 --out long.jsonl
python3 scripts/agentx_loop.py --server-pid "$PID" --lines 32 --out edit.jsonl
python3 -m unittest discover -s scripts
```

Use a new output path for each run. These scripts never store the prompt, function arguments, tool result or answer in the measurement file. They include both the canonical digest of the original request and a digest with generated tool identifiers normalized. The digest of the assistant reply keeps the raw function arguments, text and any reasoning returned by the service. Each follow-up sends the real ID back to the server. A repeated input can reuse a prefix. No client caches or returns a completed answer.

## Check the timing boundaries

Start each clock before the HTTP POST and stop after the client has seen SSE `[DONE]` and drained the HTTP body. TTFT starts at the same time and ends at the first nonempty text, function name or argument event. A generated token, an SSE event and a fragment of a JSON string are different units. We keep the event offsets and the usage counts separately. For a complete session, take the latest completion time relative to the first POST. This includes client work between steps. For overlapping requests use that same definition to count the shared waiting period once.

The [slot log filter](../scripts/agentx_events.py) reads only the timestamps of dispatch and release, the request ID for pairing, the final slot length and the truncation flag. It exports relative times without the IDs. The three [serial requests](../measurements/agent-ttot/ag3test/2048.jsonl) occupied the [single slot](../measurements/agent-ttot/ag3test/events.jsonl) for 85.590, 18.695 and 11.999 seconds. Client times were 85.607, 18.713 and 12.013 seconds. A client and a server can have different clock origins. Subtracting the relative POST time from the relative dispatch time measures the extra delay before execution compared with the first request. It includes differences in transfer and parsing overhead.

## Verify the saved state

Use a dedicated idle test process and its own private slot directory. The [slot client](../scripts/agentx_slot.py) checks for one idle slot and validates the token counts and byte counts against the local file. Restoring replaces that test slot's active history. Only restore states created locally with the same weights, model settings and compatible runtime. A slot contains the conversation and model state. Keep it and the full server logs private.

```bash
python3 scripts/agentx_events.py "$SERVER_LOG" events.jsonl
python3 scripts/agentx_slot.py save prefix.bin --directory "$SLOT_DIR" --server-pid "$PID" \
    --min-tokens 131072 --out save.json
python3 scripts/agentx_slot.py restore prefix.bin --directory "$SLOT_DIR" --server-pid "$PID" \
    --min-tokens 131072 --out restore.json
```

Report the restore time separately, check that the next request really reuses the prefix and compare generated text hashes. Successful deserialization by itself leaves those questions open.

## Which draft is used

The BF16-labelled [draft file](reproduce.md#2-weights) is 8,506,279,712 bytes. Reading its GGUF tensor directory with the pinned engine's reader gives [78 entries](../measurements/agent-ttot/draft-types.json). The nine routed expert tensors use MXFP4 and total 7,219,445,760 bytes. The other tensors comprise 27 BF16 and 42 F32 entries. This is the existing file distribution. All experiments here retain the six Q2_K_S target shards and the original draft.

[Agent tool timings and muPTI captures 13–15](agent-tool-trace.md)
