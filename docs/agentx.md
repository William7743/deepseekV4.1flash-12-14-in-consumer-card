# Two short AgentX replays

> **Later comparison.** A matching trace ID and matching lengths can still yield different prompt content. The [payload-verified replay](agentx-matched.md) checks the request bodies, output digests and sampling parameters. The early timing table below did not record request hashes.

Does the improvement from a packed output head persist on overlapping requests? These two runs did not show it. Each used the same two measured requests, and each finished without errors.

| AIPerf metric | Two-token DSpark | Two-token DSpark with the packed output head |
|---|---:|---:|
| Input tokens per request | 399 | 399 |
| Output lengths | 25, 24 | 25, 24 |
| Cached input tokens | 1, 395 | 1, 395 |
| First request ITL | 804.95 ms | 849.13 ms |
| Second request ITL | 505.23 ms | 496.97 ms |
| Mean ITL | 655.09 ms | 673.05 ms |
| Mean time to first token | 103.87 s | 104.26 s |
| Elapsed profile time | 125.36 s | 126.10 s |
| End-to-end output throughput | 0.391 tok/s | 0.389 tok/s |

The packed profile gained on the second request and lost on the first. Two requests cannot establish a reliable ranking. The client replays synthetic prompts that preserve trace structure. It does not check coding quality. The earlier short prompt tables measure a different workload.

## Method

Both profiles use one AIPerf 0.15.0 AgentX lane against one server slot, with prompt reuse available and a single warmup request. Two public session excerpts retain their first two overlapping requests. AIPerf chose a warmup from one excerpt and profiled the pair from the other. It can issue overlapping requests even with one lane. We used a 30-second dispatch window and allowed 360 seconds for responses to finish. The 65,536-token client filter selects eligible inputs. The server slot remained configured for 1,048,576 tokens.

The short duration and local excerpts require an explicit override. This is a diagnostic test and is ineligible for official leaderboard comparisons. A new replay may reconstruct slightly different lengths. The optional metrics manager logged missed heartbeats during warmup. Reported values come from completed client requests. No device telemetry claim is made.

## Reproduce

Prepare [SemiAnalysis's public WEKA traces](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/tree/23f152f6f0f9399a85901b89a6458def0ef16729) and the [1214 tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522). Use the uncompressed, unmodified JSONL file. Only the two public identifiers and selection procedure are included here.

```sh
python3 scripts/agentx_subset.py /path/to/traces.jsonl results/pairs
export PAIRS="$PWD/results/pairs"
export TOKENIZER=/path/to/tokenizer
bash scripts/agentx.sh
```

Run once with the fast profile and once with the bridge profile. Compare the phase labels and actual lengths before interpreting results. A cold first request can take minutes on a storage-bound machine.

[Per-request values](../measurements/agentx.csv) · [Summary values](../measurements/agentx.json) · [AIPerf scenario documentation](https://docs.nvidia.com/aiperf/v0.15.0/tutorials/datasets-inputs/inference-x-agent-x-mvp-benchmark)
