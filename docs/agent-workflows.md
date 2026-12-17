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

## Can the agent get past the read step?

All [nine attempts](../measurements/agent-ttot/tools/protocol) stopped at a wrong action. Keeping all three tool definitions allowed 569 input tokens to be reused after reading the file. Removing two definitions let the model make the exact edit, but only 11 tokens could be reused on that turn. It then attempted to test the directory name `conf`. The user requested the package `queue-worker`. No test ran and no successful task time was recorded.

| Policy for the second request | Attempts | Correct reads | Correct edits | Correct checks | Reused tokens at edit |
|---|---:|---:|---:|---:|---:|
| All tools, automatic choice | 5 | 5 | 0 | 0 | 569 |
| All tools, name the next function | 2 | 2 | 0 | 0 | 569 |
| Expose only the next function | 2 | 2 | 2 | 0 | 11 |

The model asked for the file a second time in all seven failures at the edit step. The [diagnostic](../analysis/agent_protocol.py) reconstructs two candidate calls from this synthetic task and compares the entire normalized message hash with each recorded response. Normalization replaces the generated tool ID and leaves every argument in the message. Unknown failures are counted separately.

The automatic screen used raw, structured and progress feedback with 32 entries, then structured and progress feedback with four. The second process used named and scoped policies in that order for the 32-entry raw case, then in the same order for the four-entry structured case. Both processes used a physical batch limit of 512, CPU AMX and grouped S4000 experts. The second also used a CPU Q8_0 projection experiment. These runs do not isolate kernel performance. Reusing one process across trials affects the first turn's page cache and prompt state. See [the earlier trace](agent-tool-trace.md) for the original service failure.

### Test an alternative tool protocol

The following protocols change the model's input. Compare TTOT only across matched runs with the same protocol. Run on a dedicated test instance. The tool implementations maintain local fixture state, validate each action before returning an observation and never execute model-supplied commands.

- `guide` keeps the three schemas stable and adds a short direction after the result of each validated action. It preserves automatic tool choice.
- `focus` adds the same direction, exposes just the next tool and clarifies what a package name means. The allowed tool list can reduce prefix reuse.
- `json` gives a controller responsibility for action order and uses a JSON Schema request for each set of arguments. The model still generates all arguments and the final receipt. These are ordinary content responses, so this case cannot establish native function-calling performance.

```bash
python3 analysis/agent_protocol.py
python3 scripts/agentx_loop.py --policy guide --server-pid "$PID" --out guide.jsonl
python3 analysis/agent_tools.py guide.jsonl
```

The first request under each native policy still exposes all three tools. A controller direction contains no package name, file name, edit text or receipt. These policies assume a known workflow. A general-purpose agent may need to choose the order itself.
