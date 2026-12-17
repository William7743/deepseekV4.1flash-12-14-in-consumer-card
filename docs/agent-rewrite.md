# When can the model reuse source text in an edit?

For these two edits, the best warm results used **up to five tokens from the current prompt**. The target model checked every proposal. A 176-token Python response took 6.13 seconds at the HTTP client, down from 7.09 seconds. A 113-token INI response took 3.95 seconds, down from 4.67 seconds. These are medians of two warm calls per task. The [four-line tool task](agent-log-task.md) took longer under the same five-token setting. These samples support testing an edit-specific policy. They do not justify a global change.

## Task and checks

The [client](../scripts/agentx_rewrite.py) builds a file, requests two numeric changes and asks for the full file back. It sends the original text and instructions. The target file stays on the client. The verifier checks every character after allowing up to two terminal line endings. The returned bytes, request digests, token counts, finish reason and cache hits must agree for each paired time. All 30 measured edit replies passed. The [four-step tool workflow](agent-workflows.md) separately tests decisions, file operations and receipts.

The server used the same six DeepSeek V4.1 Flash 1214 Q2_K_S shards, DSpark file, one slot, greedy sampling, physical batch 512 and the [single-tile prefill implementation](../experiments/agent/prefill). Each process received Python three times, INI three times, then a log lookup with two distinct results. Python consumed 225 prompt tokens and reused 221 on repetition. INI used 162 and reused 158. The first INI request reused 26 tokens from the Python prompt. Starting a new process clears placement history but can leave model pages in the OS cache.

### Total time to receive the complete response

TTOT includes prefill, decoding and draining the stream after the final marker. Rates here divide output tokens by the server's decode interval using its convention of excluding the first token. The two rates in the last column include all the HTTP time instead. The number of stream events differs from the number of tokens for both edits.

| Mode | Python TTOT, s | INI TTOT, s | Model decode, Python / INI, tok/s | Whole response, Python / INI, tok/s |
|---|---:|---:|---:|---:|
| [DSpark, cap 4](../measurements/agent-ttot/rewrite/base4) | 7.091 | 4.670 | 25.25 / 24.86 | 24.82 / 24.20 |
| [Lookup, cap 4](../measurements/agent-ttot/rewrite/copy4) | 6.419 | 4.350 | 27.95 / 26.76 | 27.42 / 25.98 |
| [Lookup, cap 5](../measurements/agent-ttot/rewrite/copy5) | **6.131** | **3.950** | **29.30 / 29.57** | **28.71 / 28.60** |
| [DSpark, reserve 16](../measurements/agent-ttot/rewrite/base16) | 7.100 | 4.722 | 25.20 / 24.58 | 24.79 / 23.93 |
| [Lookup, cap 16](../measurements/agent-ttot/rewrite/copy16) | 10.430 | 7.316 | 17.09 / 15.71 | 16.88 / 15.45 |

The improvement with five candidates relative to the original four-candidate DSpark setup is 13.54% on Python and 15.41% on INI. This comparison changes the reserve as well as the proposal rule. Four-candidate lookup uses a three-token minimum match. Five and sixteen use four. All rates are from short repeated edits with large unchanged regions. Neither workload reaches 70 tok/s.

First requests tell a different story. Python took 26.57 seconds with the reference and 26.36 with cap five, with about 19.8 and 23.6 GB of disk reads respectively. The same three-response tool task took 31.70 and 34.43 seconds. All tool replies matched. A single run per process and uncontrolled OS page residency preclude attributing these differences to the proposal mechanism alone. This experiment uses short contexts. [A separate 131,103-token tool task](agent-log-task.md) measures long-session behavior.

## Propose only from the current sequence

The [short patch](../experiments/agent/history/short/history.patch) looks for an earlier occurrence of the current token and its preceding suffix. It searches up to 131,072 prior tokens, considers at most 4,096 matching ends, and compares up to 32 suffix tokens. Tied matches may propose only the initial continuation they share. After a proposal that yields fewer than two accepted tokens the lookup pauses for two rounds. The existing DSpark sampler handles misses.

The code uses only the active prompt plus tokens the target has already generated in that request. It stores no answer or previous request in a lookup table. It requires one text sequence, zero temperature, the anchor-first layout and no stochastic verification. A match supplies candidate IDs to the existing target verification, acceptance and rollback logic. The [longer experiment](../experiments/agent/history/extended/history.patch) raises the reserve for rollback and allows longer proposals only after a suffix match of at least six tokens. The learned draft keeps its original limit. Disabling lookup with the same reserve gave nearly the same TTOT as the reference.

## Why did a longer match cost more?

[Moore Threads muPTI recordings 16–21](../measurements/agent-ttot/rewrite/mupti) used separate processes with two warmups, one recorded call and two follow-ups. Timings in this table describe the recorded host graphs. The client times above come from the uninstrumented runs. All recorded outputs, prompt and answer sizes, cache counts and draft counters match their respective warm trials.

| Capture | Edit / mode | Target graphs | DSpark proposal graphs | Rejected candidates | Target time, s | Other graph time, s | Attention, s | Query + A + B, s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16 | Python, DSpark | 36 | 35 | 0 | 6.268 | 0.906 | 0.664 | 1.302 |
| 18 | Python, cap 5 | 32 | 5 | 6 | 6.137 | 0.174 | 0.683 | 1.244 |
| 20 | Python, cap 16 | 16 | 5 | 20 | 10.587 | 0.169 | 2.326 | 2.534 |
| 17 | INI, DSpark | 24 | 23 | 3 | 4.249 | 0.615 | 0.392 | 0.903 |
| 19 | INI, cap 5 | 21 | 3 | 5 | 3.945 | 0.107 | 0.387 | 0.810 |
| 21 | INI, cap 16 | 13 | 3 | 34 | 7.425 | 0.111 | 1.391 | 1.834 |

The shorter lookup saved most of the DSpark proposal work. On Python, the longer lookup halved the remaining number of target calls but expanded ten calls to 17 positions including the anchor. Several specialized kernels were restricted to at most six positions. The target spent an additional 1.64 seconds in attention and 1.29 in the three projections. Expert timings were similar at 2.66 and 2.60 seconds. Tensor repeats went from 0.021 to 0.314 seconds. Some graph intervals include fused operations, e.g. A can include B.

The captures total 226,235 activity records. The collector reported zero drops and zero errors. Two recordings contain copies with both timestamps zero, 53 in capture 20 and 100 in capture 21. The [converter](../experiments/mupti/agent_rewrite_frames.py) counts these separately and retains their byte counts without assigning time. Its device intervals omit those copies. The [audit](../analysis/agent_history.py) accounts for rejected candidates and the final target token, checks all six trace partitions, and verifies the request digests. Device work and synchronization can overlap host nodes. Do not add their times to host duration.

## Reproduce

Run the offline checks from the repository root. The [two lookup versions](../experiments/agent/history) each have 20,000 randomized comparisons with a slow reference, plus bounds, tie and long-history cases. The checker uses AddressSanitizer and UndefinedBehaviorSanitizer.

```bash
python3 analysis/agent_history.py
bash experiments/agent/history/check.sh
```

Follow the [prefill build](../experiments/agent/prefill/README.md#build-in-an-isolated-installation) through its host patch. Apply **one** version before compiling the server in a separate copy. The short version handles `base4`, `copy4` and `copy5`. Use the extended version for `base16` and `copy16`. Set the paths as in the prefill instructions. To record a new profile follow the [trace guide](agent-tool-trace.md) with the matching CPU library.

```bash
bash experiments/agent/history/apply.sh "$src" short
# Compile the prefill server and its matching GPU library here.
export AGENT_HISTORY=copy5 AGENT_UBATCH=512 AGENT_VERIFY=off
bash experiments/agent/prefill/serve.sh
```

Use a fresh output directory in a second terminal. Set `PID` and `PORT` for this private process. Never put private traces or model inputs into Git.

```bash
out="$(mktemp -d)"
for spec in python_18_173_3 ini_15_209_3; do
    IFS=_ read -r kind entries seed repeats <<<"$spec"
    python3 scripts/agentx_rewrite.py --server-pid "$PID" --port "$PORT" \
        --kind "$kind" --entries "$entries" --seed "$seed" --repeats "$repeats" \
        --out "$out/$spec.jsonl"
done
python3 scripts/agentx_tools.py --server-pid "$PID" --port "$PORT" --rows 4 --out "$out/tools4.jsonl"
python3 analysis/agent_rewrite.py --pair --warm \
    measurements/agent-ttot/rewrite/base4/python_18_173_3.jsonl "$out/python_18_173_3.jsonl"
```
