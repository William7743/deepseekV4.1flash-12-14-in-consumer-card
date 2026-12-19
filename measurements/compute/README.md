# S4000 compute measurements

[Results](../../docs/compute.md) · [Source and commands](../../experiments/compute/README.md) · [Plan](frozen70.json) · [Selection](selection70.json) · [Integrity checks](guard70.json)

The test used one MTT S4000 with 48 GiB VRAM, a Xeon Gold 6430 host with a 15-core CPU quota and a 100 GiB host memory limit. DeepSeek V4.1 Flash 1214 Q2_K_S used the same six shards and the same DSpark companion throughout. All requests were serial and streamed. Only one disposable server ran at a time. We did not flush the host page cache.

## Order and interpretation

| Periods in execution order | Workload | Purpose |
|---|---|---|
| `proof70a` | Familiar [u02](../../scripts/fresh_switch_cases.py) | Duplicate reference work with all new paths enabled. Exclude from speed measurements. |
| `ctrl70d`, `full70d`, `dense70d` | Same familiar question | Selection only. Control, full fusion, then dense and CPU changes without device fusion. |
| `k1xbase`, `k1xcontrol`, `k1xnew` | [Python](../../scripts/fresh_compute_cases.py) | Installed, matched control, optimized |
| `k2xnew`, `k2xcontrol`, `k2xbase` | [Rust](../../scripts/fresh_compute_cases.py) | Optimized, matched control, installed |
| `k3xcontrol`, `k3xnew`, `k3xbase` | [Go](../../scripts/fresh_compute_cases.py) | Matched control, optimized, installed. The optional final installed run fit the window. |

Each period starts a new process. The first coding request in each process follows two restored pairs of 132K continuations. After that request we restore the same snapshot again and send the two long continuations. The first coding request reuses zero prompt tokens. All three coding questions were held out from screening. The matched control, dense and full builds have the same library hashes. The installed reference differs in more than the compute switches. The candidate and its matched control use a 1,536-frame expert buffer and a maximum of five draft positions on eligible short prompts. The reference allows four. The earlier asynchronous submission policy is disabled throughout.

## Files

- `learn.jsonl` contains four warm-up responses. `exposure.jsonl` contains one coding response and two long returns. Each coding response has 128 tokens and 128 nonempty content events. The long inputs have 132,227 tokens. The first has 132,159 or 132,223 cached tokens and the second has 132,223. Output lengths are 63 and 44.
- Per-request content times use relative nanoseconds. The mean ITL of a reply equals the duration between first and last text divided by its number of intervals. Group summaries report the median of individual means. P95 uses the nearest rank on all pooled adjacent text gaps. Full HTTP time includes finalization. Only the second continuation's `through_body_ns` includes the complete return, from initiating the restore through both HTTP responses.
- `*.quota.csv` and `*.faults.csv` are secondary cgroup and page-fault counters. Process storage bytes can include unrelated page traffic. The first-text boundary separates the two read windows.
- `events.txt` retains selected numerical counters. `C70` records all fused groups and rows, including eligible short prefill tails. `C71` counts dense submissions and joins at intervals. `C72` samples CPU tile tasks, GPU activation elements and checked bytes. Compare at identical call counts. The final periodic sample can be smaller than the completed work.
- [guard70.json](guard70.json) includes source digests, execution order, synthetic checks and target and draft restore counts. The 782-second interval runs from the integrated build start to the last test process exit. It excludes preparation, the small standalone checks, downloads and reporting. The original service was stopped and stayed stopped. The snapshot matched the previously verified 457,320,868-byte image. No raw conversation, model output text, credentials, private file paths or checkpoint contents are included.

## Recheck

From the repository root, Python 3.10 or later is sufficient for the audit. The plot also needs Matplotlib.

```bash
python3 analysis/compute.py
python3 -m unittest discover -s analysis -p 'test_compute.py'
python3 -m unittest discover -s scripts -p 'test_fresh_compute_cases.py'
python3 analysis/plot_compute.py
```

The script checks digests, matched-work requirements, duplicate reference checks, draft accounting and long-return criteria. A valid measurement can miss the target. Inspect `passed`, `at_31`, `comparisons` and the individual records. The published prompts now serve as reproducible examples. Use new independent prompts to make another first-exposure claim.
