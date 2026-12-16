# How many DSpark proposals should we verify?

**Keep two proposals by default.** Four reduced the time to finish one Python reply, but stretched the pauses between bursts. On both short prompts four was slower. These are [diagnostic build](../experiments/proposals/README.md) measurements with a shared process and a five-position reservation. For the installed default see [the separate clean release check](decode-release.md).

## Measure what reaches the client

Same Q2_K_S model, BF16 draft, one slot, temperature zero and no prompt reuse. We first swept one through five proposals forward and backward on each workload. The [exploration records](../measurements/decode/proposals/explore.jsonl) include the initial reads. We then recorded the coding traces, turned profiling off and compared six policies, once apiece in four blocks with the order rotated or reversed. Each [coding round](../measurements/decode/proposals/coding.jsonl) uses one 55 → 128 request. Each [short round](../measurements/decode/proposals/short.jsonl) uses X then Y, 34 → 32 each. We excluded the predeclared warm-ups, captures and drain requests from the table.

| Proposal policy | Short TPOT | Short tokens/s | Short P95 gap | Coding TPOT | Coding tokens/s | Coding P95 gap |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 2 | 58.38 ms | 17.18 | 134.89 ms | 56.76 ms | 17.62 | 148.62 ms |
| Fixed 3 | 62.80 ms | 16.01 | 157.13 ms | 53.99 ms | 18.52 | 176.71 ms |
| Fixed 4 | 65.26 ms | 15.32 | 177.84 ms | **51.88 ms** | **19.28** | 196.04 ms |
| 11 · two full acceptances before 3 | 58.49 ms | 17.24 | 153.06 ms | 54.03 ms | 18.51 | 168.55 ms |
| 12 · one full acceptance before 3 | 60.07 ms | 16.78 | 155.65 ms | 59.47 ms | 16.81 | 175.95 ms |
| 14 · step up to 3, then 4 | 60.86 ms | 16.53 | 159.20 ms | 59.33 ms | 16.86 | 187.24 ms |

We compute TPOT from the first to the last content event and take the median of the request means. Speed is the median of their reciprocals. P95 pools the gaps. Each row includes eight short replies and four coding replies. The only measured read was 561,152 bytes during one cap-three coding request. Across **134** replies, including warm-ups and captures, every output matched the corresponding reference hash and token length. Each request's logged mode matched the scheduled mode. Proposal counters change by design.

Four proposals won all four coding comparisons against two in the same block. Its median paired TPOT advantage was 4.91 ms/token. It lost all eight short comparisons by a median of 7.11 ms/token. On the short pair four raised the number accepted only from 34 to 38 while raising the number proposed from 54 to 88. Mode 11 split the short comparisons 4–4. Its median paired TPOT was 0.56 ms higher. That mixed result and longer pauses make a poor case for changing every request.

## Use muPTI to separate step cost and step count

Capture one coding request per cap, tracing host graphs and GPU activity together. Count 127 tokens after the first. Each cycle emits one main-model token plus the accepted proposals. Pair the cycles with the client timestamps, retaining the final shorter verification. Times below are means per cycle during profiling.

| Capture | Cap | Accepted / proposed | Cycles | Tokens / cycle | Draft | Main model | Feature update | Client time / cycle | Budget at 70 tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [7](../measurements/mupti/cycles-7.csv) | 2 | 76 / 101 | 51 | 2.49 | 16.98 ms | 125.99 ms | 1.25 ms | 147.53 ms | 35.57 ms |
| [8](../measurements/mupti/cycles-8.csv) | 3 | 86 / 121 | 41 | 3.10 | 20.51 ms | 146.73 ms | 1.52 ms | 172.59 ms | 44.25 ms |
| [9](../measurements/mupti/cycles-9.csv) | 4 | 92 / 137 | 35 | 3.63 | 24.03 ms | 163.69 ms | 1.41 ms | 193.18 ms | 51.84 ms |

Four spent 45.65 ms more per cycle at the client, but finished in 16 fewer cycles. The extra elapsed time outside the three host graphs includes scheduling, sampling and delivery. The 51.84 ms budget at four proposals is per **cycle**. The per-token budget remains 14.29 ms. Its main graph alone took over three times this budget.

### Where the main model spent time

The [recorder](../measurements/mupti/proposals.csv) reported 241,522 events with zero drops, invalid intervals or errors. For the next table take only full-width verifications. The count is one smaller than the complete cycle count above. Intersect the routed projections with MUSA synchronization calls and the tensor kernels beginning within those host spans.

| Capture | Full steps | Host expert span | Tensor kernel union | Explicit synchronization | Submission across the main graph |
|---|---:|---:|---:|---:|---:|
| [7](../measurements/mupti/expert-waits-7.csv) | 50 | 44.23 ms | 13.18 ms | 1.45 ms | 1.75 ms |
| [8](../measurements/mupti/expert-waits-8.csv) | 40 | 54.71 ms | 16.68 ms | 1.20 ms | 3.12 ms |
| [9](../measurements/mupti/expert-waits-9.csv) | 34 | 66.04 ms | 20.56 ms | 1.72 ms | 3.19 ms |

The columns overlap in time. The host spans include CPU work, dispatch, waits and other overhead. Subtracting the kernel union would not yield CPU execution time. Reducing explicit synchronization alone leaves most of the measured cost. Projection graph replay was enabled at two and three **target positions**, so only the first of these three full widths used it. The staged input changes on every graph. These traces motivate testing wider replay and the expert split independently.

[Recompute the matched comparisons and cycle budgets](../analysis/decode_proposals.py) · [Capture and filtering procedure](../experiments/proposals/README.md) · [Earlier width study with the hybrid build](draft-width.md)

## Five additional requests

[45 calls](../measurements/decode/proposals/transfer.jsonl) cover five additional prompts with prompt reuse disabled. Within each prompt the generated text digest and 128-token output count stayed constant. We sent limits 2, 4, 3 once, then 2, 3, 4, 4, 3, 2. The table shows the median decode rate from the two later calls per limit. The client's interval covers the first through the last nonempty content event. For complete HTTP timings see the [AgentX measurements](agent-ttot.md).

| Request | Limit 2 | Limit 3 | Limit 4 |
|---|---:|---:|---:|
| Python LRU | 19.20 | 21.09 | 23.64 |
| PostgreSQL | 18.88 | 21.28 | 23.14 |
| TypeScript binary search and tests | 19.61 | 19.77 | 21.61 |
| Explain retries in English | 15.48 | 14.41 | 13.57 |
| Explain indexes in Chinese | 14.02 | 13.66 | 12.57 |

Limit four helps the three structured examples. On the Chinese explanation the target accepted only 73 of 207 proposals at four, compared with 63 of 125 at two. Keep two as the mixed-use setting. Run `python3 analysis/decode_transfer.py` to check request order, token counts, response hashes, storage reads and proposal acceptance. The [client](../scripts/draft_transfer.py) also supports a fixed proposal limit in a fresh server process.
