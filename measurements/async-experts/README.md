# Local asynchronous expert reads

[Interpretation](../../docs/async-experts.md) · [Build and run](../../experiments/async-experts/README.md) · [Frozen protocol](frozen52.json) · [Integrity checks](verify-io52.json)

Use Python 3.10 or later. The calculation and tests require only the standard library.

```bash
python3 analysis/async_experts.py
python3 analysis/async_diagnostics.py
python3 -m unittest discover -s analysis -p 'test_async_experts.py'
python3 -m unittest discover -s scripts -p 'test_fresh_io_cases.py'
```

## Record groups

| Directory | Role |
|---|---|
| `proof52a` | In-model numerical checks, samples of 24 aligned reads and one development question. Exclude from timings. |
| `base52a` | Development comparison using the four-position routed-flow build |
| `pull52a` | Same build plus the prefill-aware pool and local native asynchronous I/O |
| `shape53a` | The combined I/O and confidence policy, including four retained rollback positions |
| `cache52a` | Synchronous read path with the new pool policy on the first development request only |
| `i1xbase` to `i4xbase` | New blind questions on the installed switch-intervals control |
| `i1xnew` to `i4xnew` | Same questions on the combined build, each in a separate process |

Each held-out period starts with two pairs of restored long requests. It continues with exactly one coding task and one long pair, which includes an explicit restore. Use the second long row's `through_body_ns` for the whole return. Keep warm-up separate. The development comparison uses a different control and a different set of questions. A development speed is never an unseen result.

The new questions are [public](../../scripts/fresh_io_cases.py). The driver preserved actual input and output counts, cached prompt tokens, draft totals, text events and hashes. Clocks are relative. Model outputs, KV bytes, raw route histories and user traffic are excluded. File-read deltas come from the server process. They include the sampled time through the HTTP body. Kernel completions cover only the asynchronously submitted projections, so the two counters have different scopes.

### Counter key

* `S51` gives the number of direct-ring frames, previous floor, ceiling and cgroup headroom at the check.
* `S52` gives cumulative submissions and completions, read errors, refused submissions, buffers compared in verification mode, completion batches and timed waits. A timed wait can expire and retry. It is not a failed read.
* `S53` samples the confidence score times 1,000. It logs planned width before the final remaining-output check. Use the server’s reported proposal count for acceptance.
* `R25` covers the whole direct ring, including synchronous paths. Its worker time includes overlapping calls. Never substitute it for client wall time.

### CPU-only evidence

[Aligned-read test](micro/check52.csv) exercises 154 successful completions, one deliberately short completion and one submission refused before issue. Its input is an unmodified local file. The binary checks every successful projection and the fallback for the two negative cases. It also samples the entire aligned buffers on the first 24 successful operations.

[Cache simulation](micro/sim51.csv) summarizes a retrospective model on nine earlier calibration traces. Each layer visit counts an expert once regardless of the number of speculative positions that request it. It models complete weight triplets in a pooled cache and assumes the 3,450 GPU and 6,550 host-prior triplets are resident. The simulator uses prefill and past demand only for each eviction. The same nine traces informed the startup prior. This is a development estimate with no unseen-traffic claim.

At 368 triplets, policy 0 approximates the earlier length-of-residence bonus without physical I/O timing. Policy 1 uses exact recency. Policy 11 uses the selected tail and repeat bonuses. Remaining policy IDs are development sweeps. `reads` counts misses in triplets, `step_one` counts the first verification step, `excess` counts misses beyond the first per layer visit, `layers_clear` counts visits with no miss and `burst` counts visits with at least three. The actual engine reserves individual projections. The simulation ignores partial residence, changing host pressure and compute overlap.
