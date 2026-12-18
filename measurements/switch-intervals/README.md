# First coding request after a long session

[Report](../../docs/switch-intervals.md) · [Experiment design](frozen34.json) · [Offline audit](../../analysis/switch_intervals.py) · [Replay](../../experiments/switch-intervals/README.md)

## Paired experiment

Eight fresh server processes served four questions. Each process first ran three long conversation pairs. It then received exactly one coding request followed by another long pair. The last two processes also ran synthetic appends. The 76 individual responses make 38 pairs across builds. Only the four first coding replies per build enter the first-use rate.

| Question | Order | Previous release | Candidate |
|---|---|---|---|
| Python transpose | Previous → candidate | [u1xbase](u1xbase/exposure.jsonl) | [u1xnew](u1xnew/exposure.jsonl) |
| Rust unique character | Candidate → previous | [u2xbase](u2xbase/exposure.jsonl) | [u2xnew](u2xnew/exposure.jsonl) |
| Go duration | Candidate → previous | [u3xbase](u3xbase/exposure.jsonl) | [u3xnew](u3xnew/exposure.jsonl) |
| TypeScript grouping | Previous → candidate | [u4xbase](u4xbase/exposure.jsonl) | [u4xnew](u4xnew/exposure.jsonl) |
| Append 256 or 1,536 | Previous → candidate | [Control](u4xbase/append.jsonl) | [Candidate](u4xnew/append.jsonl) |

The [release checks](live34/validation.json) refer to a separate nine-request test using [three warm-up pairs](live34/learn.jsonl) and [one coding question and return](live34/exposure.jsonl). These are excluded from the above results. Library names in the lock identify the test processes. Local launchers also include machine-specific paths and are represented by digests. The public [runner](../../scripts/first_trials.py) performs the same timing protocol.

## Reading the files

- Every JSON line represents a complete stream. The fields `content_ns`, `done_ns` and `total_ns` are relative to an individual HTTP request. The matched streams contain exactly one nonempty text event per emitted token.
- `issue_offset_ns` and `through_body_ns` start before the explicit slot restore. For a long pair use the second record's `through_body_ns` for the time to restore and finish both replies. Do not sum the two cumulative clocks.
- An auxiliary recorder in this run overwrote `restore_ms` with a CPU measurement interval in nanoseconds. All 280 affected rows were checked against the separate, rounded `*.quota.csv` data. Those values now appear under `quota_window_ns`. For an actual long restore the lost `restore_ms` is null. A request without a restore retains 0. Other drivers kept their original timers. We never infer a standalone restore duration from the issue offset. The [session checks](session-checks34.json) count successful target and draft restores separately.
- CPU quotas cover the cgroup, including its other processes. `cores` divides cgroup CPU time by elapsed time from first text through finalization. `throttled` counts scheduler periods in which the quota was reached. `throttled_ms` can accumulate waiting time on multiple cores. It is not additional client time.
- `*.faults.csv` contains process page-fault deltas. Bytes read refer to physical storage reads charged to the server before and after first text, excluding snapshot restoration. The file cache was not flushed. `events.txt` contains selected engine counters. The checked-in files omit text, raw routing histories, activations, private paths and KV contents.

## Development and rejected changes

The same small set of development questions was reused for scheduling decisions. Schedules of different lengths have to be compared over their common prefix, with the warm and timed phases kept separate. Some changes were measured under different initial page residency. These screens are exploratory.

| Directories | What changed |
|---|---|
| [meter29a](meter29a) | Recorded per-node graph timing on the previous release. [Cycles](meter29a/cycles.json) show the first d01 reply at 183.80 ms per verification vs 155.63 on its final repeat, which had zero post-first-text reads. Instrumentation adds overhead. |
| [cap29a](cap29a), [gate29a](gate29a) | Fifth position on every eligible block or after two full acceptances and high prefix survival. Both changed the d09 answer compared with meter29a. These rates do not count as matched gains. |
| [free29a](free29a), [free29b](free29b) | Remove the startup penalty on device-capable tiled experts. Change preloaded triplets from 2,730 to 3,030. |
| [freq30a](freq30a), [wake30a](wake30a) | Warm the next known dense tensors while the GPU runs. The first two coding cases split. |
| [work30a](work30a), [burst30b](burst30b), [burst30c](burst30c), [wait30a](wait30a) | 16 workers / 4,000 spins, 18 / 3,500, 20 / 2,000 and 14 / 6,000 with explicit thread binding. In these runs the first three coded at 20.48, 20.53 and 20.57 tokens/s. The 20-worker configuration was throttled in 78 of 131 sampled coding periods. |
| [check31a](check31a), [proof32a](proof32a), [prooft32](prooft32) | Bitwise checks of the overlapped shared down projection, two-launch pair scheduling and mixed-launch scheduling. Checked configurations repeat operations and should not be used as speed results. |
| [pair32a](pair32a), [mix32a](mix32a), [tandem32a](tandem32a) | Pair and single work in separate launches, in one launch and with the shared branch. Use d01 and d05 for the common subset. |
| [bare33a](bare33a), [sh31b](sh31b), [combo33a](combo33a) | At 18 workers and 2,200 spins, first disable both features, then add the shared operation, then enable both. Coding rates were 20.61, 21.00 and 20.96 tokens/s. |
| [lead33a](lead33a), [tilt33a](tilt33a), [plain34a](plain34a) | Main-query split at 35% with pairing, then a separate 60% split with 3,290 startup triplets. The selected case used 35%, 3,030 triplets and shared overlap without pairing. |

The [paired microbenchmark](micro/pair32.csv) uses two vectors per matrix, two matrix shapes, two output placements, seven pair counts and both test orders. The [checker](../../analysis/twin_kernel.py) excludes baseline rows from the comparison count. The eight `vector*.txt` files contain auxiliary CPU kernel tests using the [existing host checker](../../experiments/first-use/check-dot.c). Variants 1 and 2 tried integer pre-scaling alone or with packed activations. Variants 3–8 explored a VBMI product lookup, packing, unrolling and prefetching. None consistently improved the integrated host dot product, so none was selected.
