# Validation of the running hybrid profile

The [deployed revision](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/tree/8f00f944649b624e8d2f1ec87044bc9ea4172a32) was configured for one local user on one S4000. The 1214 Q2_K_S model, BF16 DSpark draft and 14 host threads were unchanged. The server reported one slot and a 1,048,576-token configured window. Only short contexts were exercised. Total device usage was about 40,830 MiB after the final test.

The chosen `hybrid` profile uses a two-token draft cap with the confidence threshold disabled, a 3,450-entry GPU expert cache and a 54% assignment cap. This choice favors repeat streaming latency on the measured hardware. The [AgentX experiments](agentx-matched.md) used `hybrid-wide`, which also schedules resident experts in larger prefill batches. Use the [reproduction guide](hybrid.md) for both profiles.

## Live validation

Eight sequential requests alternated between two fixed questions, using 34 input tokens and 32 generated tokens. Each answer arrived in 32 nonempty text events and matched the corresponding reference SHA-256. Request prefix reuse was disabled. The separate test server was stopped, making host memory available to the live service. The OS page cache was left intact. These numbers describe this launch, without establishing a controlled effect of removing the second process.

| Selection | Median ITL | P95 gap | Median decode rate | Process reads |
|---|---:|---:|---:|---:|
| All eight | 88.01 ms | 655.66 ms | 11.36 tok/s | 21.05 GB |
| Final four | 81.99 ms | 190.26 ms | 12.25 tok/s | 0 B |

The first two replies had mean intervals of 431.70 and 233.43 ms. The slowest intervals matter even when the median is attractive. To [audit the timestamps](../measurements/release-streaming.jsonl), run `python3 analysis/release.py`. The interval statistics use 31 gaps per request. The read counter spans the whole request, including prefill.

## Independent checks

The three short [held-out prompts](../measurements/release-checks.json) covered arithmetic in Chinese, Python string reversal and JSON sorting. The bridge and hybrid profiles returned the same correct text for each. We always ran the bridge first, so we did not use these trials for speed comparisons. The tests cannot establish overall reasoning or coding quality.

After switching, the server returned the expected arithmetic and capital-city answers. A 28-token KV test saved a 22-token prefix to a 2,016,424-byte snapshot, cleared the slot, restored 22 tokens and reused all 22. The first generated token after the full prompt matched the original. We also checked the response path and the server's exit code separately before rollout.

The [step budget](budget.md) gives an estimate for this implementation. There is no verified 70 tok/s result for this hardware and model here.
