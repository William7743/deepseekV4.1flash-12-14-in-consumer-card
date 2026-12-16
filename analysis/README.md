# Recompute the latency tables

Run these commands in this directory with Python 3.9 or newer.

```sh
python3 summarize.py
python3 -m unittest -v
```

The committed data are sufficient for both commands. Each line in [data.jsonl](data.jsonl) contains relative arrival times for the 32 nonempty text chunks of a single request. For these prompts the server reported 32 output tokens. The raw response text and absolute times are excluded. Output digests identify changes on the two fixed prompts. They provide no estimate of general model quality.

The individual input files preserve the prompts as originally prepared for a 64-token probe. The measured runs and [client](../scripts/bench.py) override the cap to 32. Both prompts expand to 34 tokens with the tested chat template.

## Labels

| Label | Settings |
|---|---|
| affinity2 | 10 layers of routed experts on GPU. One primer pair, then paired tests with default placement, socket 1, socket 0, socket 0, socket 1, default. CPU masks were applied to the running process. |
| control | NUMA-local CPU execution and packed Q8 projections, GPU output projection, ordinary decoding |
| twoflow | Same CPU placement, DSpark with up to 2 draft tokens and a locally corrected GPU kernel for projection of multiple rows |
| finalmeasure | Repeat of twoflow after restarting the server |
| specflow | DSpark with up to 5 draft tokens |
| confcheck | DSpark with up to 5 draft tokens and a confidence threshold of 0.60 |
| dmaflow | Two-token DSpark with the packed MUSA bridge on the output and large attention projections |
| headflow | Two-token DSpark with the packed MUSA bridge on the output alone |

The first test consists of 14 requests. Each remaining test consists of eight requests in XY order, repeated four times. The first two in each run are identified as primers. For each non-affinity profile we also report the final four requests separately. These are repeated-input measurements. Check the recorded storage counters before treating a run as warm. There was no system-wide page cache reset. The last four requests are a window of observation, not four independent samples of production traffic.

## Metrics

- Mean ITL for one request equals the elapsed time between first and last text events divided by 31.
- Median request ITL is the median of these means. Median decode speed is the median of the individual reciprocal rates. Taking a reciprocal after taking the median can differ slightly when the sample count is even.
- P95 gap uses the nearest rank over the pooled gaps. The original per-row field `reported_p95_gap_ms` was a screening estimate using a rounded index. The summary recomputes its own P95 from the timestamps.
- Reads come from differences in the server process's Linux `read_bytes` counter. They include reads by the whole process. They cannot identify the individual tensors responsible.

The optional `--extract` mode is an import tool for the original experiment archive. It is unnecessary for reproducing the published summaries. It overwrites the analysis files and should only be used with a trusted archive.
