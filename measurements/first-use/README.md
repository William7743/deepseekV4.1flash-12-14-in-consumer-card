# First-use measurement inventory

[Interpretation](../../docs/first-use.md) · [Replay](../../experiments/first-use/README.md) · [Offline report](../../analysis/first_report.py)

Each JSON line describes a completed HTTP stream. The measurement program sent real requests to one local server. It replayed two previously captured long AgentX request bodies around original coding prompts. The results apply to the tested continuation workload only. Official AgentX benchmark coverage is much broader.

## What can be compared

The primary result is in [heldout](heldout). The [plan](heldout/plan.json) and [server and client lock](heldout/lock.json) record the selected configuration and case order. The four clean processes ran in control, candidate, candidate, control order. In each process, `learn.jsonl` contains three pairs of long continuations and no coding warm-up. Then `exposure.jsonl` contains six fresh coding tasks alternating with six long pairs. Each of the 12 tasks appears once per system. Two tasks per system are also the first coding request of a newly started process. No system-wide cache eviction was used. Cold here refers to a new coding workload after long traffic. The OS file cache and storage device can retain data between processes.

| Development folders | Question |
|---|---|
| [ram-reference](ram-reference), [blended](blended) | Same 2 GiB server cache, nine-task development histogram in the candidate, three unseen development questions and a separate return to a repeated Python question. All memory scans off. |
| [light](light), [pin](pin), [suffix](suffix) | Keep initial GPU placement, test 15 spread-bound workers, or substitute a short current-text match as a greedy proposal. All use the 2 GiB prompt cache. |
| [cold-control](cold-control), [seed](seed), [preserve](preserve), [edge](edge), [bank](bank), [dock](dock), [wake](wake), [port](port), [sprint](sprint) | Long-only primer with RAM prompt cache disabled. Different amounts of expert preloading, live migration, host preparation and device work. The operator meter was on for preserve and port. |
| [tier-gpu](tier-gpu), [tier-cpu](tier-cpu), [tier-distinct](tier-distinct), [tier-mix](tier-mix), [tier-early](tier-early) | Explicit memory scans and 2 GiB prompt cache. Use [tier_report.py](../../analysis/tier_report.py). The scan itself lengthens finalization. |
| [tier-late](tier-late) | Attempted earlier handoff with a guard that prevented the prefill exchanges. Kept separately as a late-only run with an additional familiar phase. |
| [control](control), [ahead](ahead), [priority](priority), [direct](direct), [ring](ring), [flow](flow), [ready](ready), [cohort](cohort), [joint](joint), [nine](nine) | Early screens with no RAM prompt cache. All had three unrelated coding warm-ups before the long primer. They cannot establish first-ever coding performance. |
| [draft-gpu](draft-gpu), [draft-host](draft-host), [wide](wide) | Alternative draft placements and a five-proposal screen. The latter changed an answer and was rejected. |
| [meter](meter), [calibration](calibration) | Only the nine development IDs listed in [prior.py](../../experiments/first-use/prior.py) contribute to the final histogram. Repeated identical calibration requests count only once. |
| [pressure](pressure) | Early trial with extra memory pressure from the standby process. Excluded from controlled comparisons. |
| [overlap](overlap) | Four timing blocks with request order held fixed and early work disabled, enabled, enabled, disabled. Includes an unrelated coding primer. |
| [micro](micro) | Independent kernel, I/O and histogram data. No complete-service claim follows from a microbenchmark. |

## Definitions

- `L` is one restore followed by two ordered requests. Each has 132,227 input tokens. The restored path reuses 132,159. When the server's RAM cache supplies a longer match, it reuses 132,223. The two output lengths are 63 and 44. Compare like cache counts at the same position.
- `C` is the previous 55-token example. `d01`, `d05` and `d09` are the three development screens. `h01` through `h12` make up the reserved evaluation. See [case definitions](../../scripts/first_cases.py). The system never sees these labels in the HTTP body.
- `content_ns` records each nonempty text arrival relative to POST initiation. These streams have one nonempty event per generated token. The rate is the number of intervals divided by first-to-last elapsed seconds. A response ending early uses its actual length. Request medians and pooled rates answer different questions.
- `total_ns` ends at completion of the HTTP body. Time from last text to that point includes finalization. `through_body_ns` and `issue_offset_ns` are relative to the beginning of that trial. The second request's `through_body_ns` already includes the restore and the first response.
- `restore_ms` and `slot_read_bytes` describe the same restore on both rows of a long pair. Count them once. No coding trial performs a restore.
- `prefill_bytes` and `decode_bytes` are Linux server-process read-counter deltas split at first text. The second window includes response finalization. These are neither a bus analyzer nor a count of exclusively expert-weight bytes. Re-reads can exceed the number of unique weights. Units in the reports use decimal GB for I/O and binary GiB for capacities.
- `*.faults.csv` holds process minor and major fault deltas. `events.txt` is an allowlisted subset of numeric runtime messages. It is not a sequence of responses. `tiers.csv` reports finalization scans and `spans.csv` contains sums of disjoint local timing intervals. All timestamps in raw memory and per-token routing traces stay private.
- Each aggregate histogram row is one layer and expert. It counts verification forwards containing the expert, assigned token positions, independent cases with a decode hit, cases with a decode hit absent from prefill, cases with a prefill hit and cases reaching the eight-position tiled path in prefill. The final table has 40 × 384 rows. A separate three-case table belongs only to the overlap experiment.

## Timing limits

One machine, one model build, one conversation fixture and a small number of original coding questions cannot establish a general service floor. Single-token timings inside speculative bursts can be much shorter than the gaps between verification cycles. Report first text, full completion, rate and P95 gap together. No GPU utilization percentage is inferred from elapsed kernel time. Hash agreement checks repeatability on these inputs only.
