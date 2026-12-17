# Finding one build in 131,103 tokens and checking two tool results

The [build assistant](../scripts/agentx_tools.py) generated 8,690 log entries with a single release candidate 47% of the way through. DeepSeek V4.1 Flash 1214 selected the right run ID in a streamed native function call. The local harness returned two different artifact and error code pairs in independent branches of that same conversation. The model returned each exact expected pair and stopped naturally. The tool emulates a local lookup. The log is a fixture, with no customer data or external service latency.

## One client, one S4000

**Time to the first complete answer was 2,556.89 s** from the initial POST to the end of branch A. This includes the assistant's tool request, local lookup, follow-up POST, prefill, decode, usage and final HTTP read. Adding branch B brought the three-request wall time to **2,559.72 s**. The same process ran all three requests again after a slot save, with a matching in-memory prefix. That took **5.75 s through A** and **8.05 s through B**. Each call ran the model. Normalizing generated tool call IDs yielded equal request and reply hashes across both trials.

| Trial and call | Input | Cached | Output | First content | Client TTOT | Server prefill | Decode tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Empty slot, lookup | 131,103 | 0 | 43 | 2,549.14 s | 2,552.21 s | 2,546.98 s | 8.24 |
| A | 131,176 | 131,146 | 12 | 3.47 s | 4.66 s | 3.32 s | 9.22 |
| B | 131,174 | 131,146 | 10 | 2.12 s | 2.82 s | 1.98 s | 12.98 |
| Repeated lookup | 131,103 | 131,099 | 43 | 1.23 s | 3.01 s | 0.22 s | 15.78 |
| A | 131,176 | 131,146 | 12 | 2.02 s | 2.74 s | 1.89 s | 15.35 |
| B | 131,174 | 131,146 | 10 | 1.77 s | 2.29 s | 1.63 s | 17.31 |

Initial prefill averaged **51.47 input tokens/s** and accounted for **99.50%** of the three-call window. Server decode speed is (reported output tokens − 1) divided by the server's decode time. The lookup returned eight content-bearing stream events for 43 tokens. Using one token per event would give misleading results. Saved context counts include one extra position on each of the first two requests relative to input plus output minus one. This server places accepted speculative tokens in the slot before processing stop conditions one token at a time. The audit allows at most the active two-token draft cap on a natural stop, checks the acceptance counts and keeps the exact slot boundary check for fixed-length traces. Extra positions do not count as outputs.

The model process read 105.31 GB across the first three POSTs and zero bytes from storage across the repeat, using Linux process read counters. The OS page cache was left intact. Samples every 12 s recorded 96.21 GiB peak RSS including mapped files and no cgroup OOM kills. The separate save took 0.702 s for 131,183 positions and 453,809,044 bytes. No disk restore occurred between trials. Timing excludes model startup, template size checks and the save. A few short low-priority, single-worker builds overlapped the initial prefill. Each condition ran once. This is a functionality and latency measurement. The [public arrival replay](agent-arrivals.md) uses different requests, timing and output lengths.

## Configuration and checks

The target and mixed-format DSpark weights match [the earlier task tests](agent-workflows.md#which-draft-is-used). Use the [prefill build](../experiments/agent/prefill/README.md) with AMX, grouped GPU experts and host Q8_0 projections, guarded placement, a 16,384 logical batch, a 2,048 physical batch and four checkpoints. The server reserved up to four draft tokens and used two for long prompts. Verification was off. This trial included the periodic counters for indexing, AMX and Q8_0. The public launcher defaults to disabling those counters for timing.

Run the following after exporting the build and weight paths. Keep the server log and snapshot private.

```bash
set -euo pipefail
umask 077
lab="$(mktemp -d)"
export SLOT_DIR="$lab" PORT=18082 CACHE_MIB=2048
AGENT_UBATCH=2048 AGENT_VERIFY=off bash experiments/agent/prefill/serve.sh >"$lab/server.log" 2>&1 &
PID=$!
trap 'kill -TERM "$PID" 2>/dev/null || true' EXIT
until curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1
do
    kill -0 "$PID"
    sleep 1
done
python3 scripts/agentx_sample.py --pid "$PID" --log "$lab/server.log" --interval 12 \
  --result "$lab/longtool.jsonl" --out "$lab/stats.jsonl" &
sample=$!
run_build_task() {
    python3 scripts/agentx_tools.py --port "$PORT" --server-pid "$PID" --seed 219 \
        --rows 8690 --min-input 131072 --out "$lab/$1.jsonl"
}
run_build_task longtool
wait "$sample"
python3 scripts/agentx_events.py "$lab/server.log" "$lab/events.jsonl" --count 3
python3 scripts/agentx_slot.py save tool.bin --min-tokens 131072 --port "$PORT" \
    --server-pid "$PID" --directory "$lab" --out "$lab/after.json"
run_build_task repeat
python3 analysis/agent_log_task.py "$lab"
kill -TERM "$PID"
wait "$PID"
trap - EXIT
```

To audit the [published measurements](../measurements/agent-ttot/log128/host2048) without a model or GPU, run `python3 analysis/agent_log_task.py measurements/agent-ttot/log128/host2048`. The audit regenerates all three expected replies and request digests from the seed. Semantic success and exact canonical reply bytes are reported separately.
