# S4000 read timing records

[Report](../../docs/early-io.md) · [Build](../../experiments/early-io/README.md) · [Analysis](../../analysis/early_io.py) · [Elapsed time and source checks](completed68.json)

The complete hardware window lasted 836 seconds from build start to the last replica exit. The original service was stopped before the study. The temporary endpoint ran on the loopback interface and was closed after the tests. The original saved slot matched all 457,320,868 bytes before and after.

| Study | Order, one process per item | Interpretation |
|---|---|---|
| [Primary plan](frozen68.json) | `proof68a` · `q1xbase`, `q1xlate`, `q1xnew` · `q2xnew`, `q2xlate`, `q2xbase` | Verification on a familiar question, then [Python and Rust](../../scripts/fresh_early_cases.py) with order reversed |
| [Follow-up plan](frozen69.json) | `dev68a` · `r3xlate`, `r3xflow`, `r3xbase`, `r3xnew` | Verification of helper submission, then [Go](../../scripts/fresh_helper_case.py). The optional last period fit the budget. |

`base` denotes the installed profile running as a separate replica. `late` uses the corresponding candidate with normal submission timing. `new` submits on the graph threads earlier in the same layer. `flow` submits from six extra threads. The primary and follow-up candidate builds differ. Analyze them separately. Verification runs duplicate arithmetic and compare reads. They are excluded from timing comparisons.

Each directory has four warm-up responses in `learn.jsonl` and the three subsequent responses in `exposure.jsonl`. A long pair starts from a restored snapshot. The first coding turn has zero cached prompt tokens and generates 128 tokens. Immediately after that turn we return to the archived long pair. Both continuations take 132,227 input tokens, with 132,159 or 132,223 reused. Each of the 12 processes recorded three successful restores of both target and draft. See [primary](guard68.json) and [follow-up](guard69.json) checks. The raw KV cache, actual prompt archive, user content and model outputs are excluded.

## Measurement definitions

- Relative client event times are in nanoseconds. Decode speed is the number of intervals divided by the duration from first to last text. A coding reply has 127 intervals. ITL is the average interval within a reply. Report the median of those averages across replies. P95 is nearest-rank across the pooled gaps in a group.
- First text uses the first nonempty content event. Full HTTP includes finalization. `through_body_ns` for the **second** long response spans restoration and both requests. Summing this field across the two responses double-counts the first.
- `decode_bytes` is server process storage traffic from first content through response finalization. It includes other file I/O. `*.quota.csv` tracks cgroup usage from first text through response completion. `*.faults.csv` records page fault deltas. None of these counters directly measures time blocked on a particular read.
- The `events.txt` files keep allowlisted numeric diagnostics. `E68` records early submissions, owners, fallback and the sum of per-descriptor lead times from submission return to the gate hook. These intervals can overlap. `E69` includes joins for the helper phase. `S52 waits` counts empty timed collection calls. These are request-path counters and may include small prefill tails. The verification logs include checks of 24 buffers per proof. They do not verify every matrix twice.
- The two timing candidates on Python and Rust match on benchmarks, cached lengths, text hashes and draft counters. The Go candidates agree with one another. The installed Go text hash differs, and the audit omits that relative coding speedup. No correctness grade is inferred from a hash.

The [CPU boundary check](fixture.csv) uses synthetic weights and inputs, with a return to short prompts and a decode that crosses position 4,096. It is separate from the S4000 results.

## Recompute from the repository root

```bash
python3 analysis/early_io.py
python3 -m unittest discover -s analysis -p 'test_early_io.py'
python3 -m unittest discover -s scripts -p 'test_fresh_early_cases.py'
python3 analysis/plot_early_io.py
```

The chart alone needs Matplotlib. The timing audit requires Python 3.10 or later and the standard library. The audit checks run order, source and prompt digests, slot integrity, per-event timing, matched output, AIO accounting and the 31 tokens/s and long-context criteria.
