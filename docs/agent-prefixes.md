# How much of an AgentX request carries over to the next turn?

The [public WEKA trace](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/tree/23f152f6f0f9399a85901b89a6458def0ef16729) contains **393 sessions and 98,827 model requests**. Of those requests, 52,430 have at least 131,072 input tokens. This matters for a single-slot coding agent. Short tool replies can spend much of their time on a small observation. A longer conversation may have thousands of new input tokens and hundreds of tokens to generate on the next call.

| Request stream | Eligible adjacent pairs | Pairs sharing at least 64 tokens | New input P50 / P90 | Output P50 / P90 | Prior prompt fully shared |
|---|---:|---:|---:|---:|---:|
| Outer | 55,338 | 53,588 (96.8%) | 1,664 / 4,480 | 612 / 3,483 | 49,936 |
| Nested | 37,470 | 30,646 (81.8%) | 1,024 / 6,464 | 272 / 1,050 | 29,821 |

Percentiles and the last column use pairs with a shared prefix. On outer calls with a prefix and at least 131,072 input tokens, the median new input remains **1,664**, and median output increases to **692**. Of the 42,140 qualifying pairs, 8,254 have at most 512 new input tokens. A policy tuned only on very short tails misses most of this subset.

The [analysis](../analysis/agent_prefixes.py) compares adjacent prompts with the same model in recorded order, matching contiguous 64-token block IDs from the start. A nested group starts its own sequence and breaks adjacency on the outer stream. The 1,697 group containers do not count as requests. IDs stay within their original scope. New input means the second prompt length minus the common prefix. Rewind means the first prompt length minus that same prefix. We have no block IDs for outputs in this calculation. Some of the new prompt may include the previous reply. These numbers describe the trace. Actual cache reuse also depends on rendering, tokenization, server state and checkpoint placement.

Across the two levels, 79,757 of 84,234 pairs with a shared prefix extend or repeat the previous prompt. For 3,511 pairs both prompts have a nonempty suffix after the common prefix. The other 966 shorten the previous prompt. Among the 3,511 forks the median rewind is 448 tokens and the 90th percentile is 93,120. This is why we test a small append, a longer append, a changed tool result and a return from a saved slot separately.

## Select additional requests

[Published counts and quantiles](../measurements/agent-ttot/extensions/prefixes.json) and [request hashes](../measurements/agent-ttot/extensions/catalog.json) contain no token IDs or prompt bodies. To reproduce them use the [AgentX setup](agentx.md) and AIPerf 0.15.0. Supply a zstd-compressed copy of the trace and the pinned tokenizer. The analysis checks the SHA-256 of the decompressed JSONL.

```bash
set -euo pipefail
umask 077
lab="$(mktemp -d)"
python3 analysis/agent_prefixes.py "$TRACE_ZST" "$lab/prefixes.json"
cmp "$lab/prefixes.json" measurements/agent-ttot/extensions/prefixes.json
python3 scripts/agentx_long_inputs.py --tokenizer "$TOKENIZER" --trace "$TRACE_ZST" \
    --out "$lab" --extensions
```

The [original three bodies](agent-arrivals.md) matched the first three generated lines byte for byte. AIPerf generates synthetic text with block reuse. A fixed completion cap and ignored EOS make this a performance test. The [build-log workflow](agent-log-task.md) separately checks task correctness at a natural stop.

After restoring the conversation ending at index 284 in an idle, isolated test server, select index 289 to measure a 1,664-token source extension. This skips indices 285 through 288 and their think times. The gap from 288 to 289 alone is 384 tokens. A separate burst from 290 through 294 preserves the original relative arrival times of those five requests. Record restoration time separately. Catalog checks happen before the first POST.

```bash
case_file="$lab/extensions.private.jsonl"
catalog=measurements/agent-ttot/extensions/catalog.json
python3 scripts/agentx_session.py --port "$PORT" --server-pid "$PID" --case "$case_file" \
    --catalog "$catalog" --select 289 --timing serial --out "$lab/extension.jsonl"
python3 scripts/agentx_session.py --port "$PORT" --server-pid "$PID" --case "$case_file" \
    --catalog "$catalog" --select 290 291 292 293 294 --timing arrival --out "$lab/burst.jsonl"
```

Indices 332 and 333 give a separate 592-token completion after priming on 332. Indices 347 through 349 include a 1,503-token and an 846-token completion. The request catalog states source lengths. Verify server usage and cache counts before comparing client timings.
