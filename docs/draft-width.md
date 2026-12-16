# Draft width on the hybrid path

The draft can propose more tokens than the target accepts. Increasing the cap from two to five added 43 proposed tokens on the last two replies, of which only six more were accepted. The time needed to verify larger batches outweighed the reduction in verification calls in this sample.

Each setting received the same X/Y prompt pair four times. All 32 output hashes matched. Execution order was 3, 2, 5, 4 with a fresh hybrid process for each cap. Prefix reuse was off, draft sampling was greedy and the draft confidence threshold was zero. The target and draft weights were unchanged. The last two requests at every cap had zero process storage reads, including prefill. That small common window is useful for diagnosing the computation. We also report the larger windows to show sensitivity to host cache state.

| Cap | Proposals accepted / proposed, final pair | Final pair median ITL | Final pair gap P95 | Last four median ITL | All eight median ITL |
|---|---:|---:|---:|---:|---:|
| 2 | 34 / 54 | 82.30 ms | 189.04 ms | 82.30 ms | 112.65 ms |
| 3 | 36 / 73 | 90.30 ms | 226.43 ms | 91.09 ms | 312.58 ms |
| 4 | 38 / 88 | 94.09 ms | 257.64 ms | 95.50 ms | 291.30 ms |
| 5 | 40 / 97 | 98.46 ms | 301.99 ms | 99.88 ms | 218.99 ms |

The final pair has only two request means and 62 event intervals. The P95 uses nearest rank across those intervals. The process read volumes over all eight requests ranged from 60.5 to 122.6 GB. Avoid attributing differences in the all-eight column solely to draft width.

## Confidence threshold

The same draft model has a confidence head. A second trial used the same four-pair protocol and set `--spec-draft-p-min 0.60` at caps two and five. All 16 additional replies matched and the final pair of each process had zero storage reads.

| Cap | No threshold | Threshold 0.60 | Accepted / proposed at 0.60 |
|---|---:|---:|---:|
| 2 | 82.30 ms | 87.39 ms | 29 / 40 |
| 5 | 98.46 ms | 94.47 ms | 31 / 46 |

The threshold reduced the number of tokens sent for verification. It helped with a five-token cap, but it removed useful candidates from the shorter draft. Two with the threshold disabled remained fastest on the common final pair. These are descriptive comparisons of small windows. The [confidence trial data](../measurements/widths-confidence-060.jsonl) also preserve every earlier request. To reproduce it in an experimental copy of the hybrid launcher, append `--spec-draft-p-min 0.60` to the `spec` argument array before launching.

## Reproduce

After [building the hybrid profile](hybrid.md), use one cap at a time. The default remains two. The four launch profiles here are identical apart from `--spec-draft-n-max`. Each cap must be set at process startup on this pinned source revision.

```bash
HYBRID_DRAFT_MAX=3 PORT=18082 bash scripts/serve.sh hybrid
```

Run the client in another terminal, stop the server after the batch, then repeat with the other caps and distinct output paths.

```bash
python3 scripts/bench.py --port 18082 --rounds 4 --out results/width3.jsonl
python3 analysis/widths.py
```

The analysis command reads the [archived 32 requests](../measurements/widths.jsonl). The original runner additionally sampled the server process read counter immediately before and after each full request. These counts include prefill, unlike the decode-only read counters in some earlier series. All four server processes and all four clients exited successfully.
