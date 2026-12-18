# First coding request, rollback and CPU measurements

[Read the conclusions](../../docs/pass-cost.md) · [Reproduce](../../experiments/pass-cost/README.md) · [Recompute the hardware comparison](../../analysis/pass_cost.py)

## Hardware

The [frozen manifest](frozen65.json) contains the actual baseline and candidate library and launch-file digests, the question-set digest, eight fresh process labels and the decision criterion. The [completion record](post65.json) covers the original screen and locked comparison. The [depth probe plan](probe65.json) and [final checks](depth-checks65.json) cover a later development-only diagnostic, including the complete 1,426-second test window and final session verification.

| Folders | Meaning |
|---|---|
| `proof65a` | In-model duplicate checks, one warm pair, a familiar request and a long return. Exclude these timings from performance claims. |
| `control65a` | Development control, the preceding confidence policy |
| `fixed65a` | Fixed five proposals with one-token follow-up. The second coding answer differs. |
| `smart65a` | Confidence gating with one-token follow-up, chosen in development |
| `nofollow65a` | Fixed five with immediate redrafting. The first task cleared 31 tokens/s. |
| `depth65a` | Same six libraries as `smart65a`, changing E49_ROLLBACK from 5 to 4. Use the first nine requests only in both. |
| `p1xbase` … `p4xbase` | Installed switch-intervals control, one new question per process |
| `p1xnew` … `p4xnew` | Matched candidate periods, using the exact archived graph variant |

Each primary arm ran two long pairs in `learn.jsonl`. The `exposure.jsonl` files contain the first coding reply followed by the two long replies. Use the second continuation's `through_body_ns` to count the restore once. The fourth process pair has an additional `append.jsonl` with 256 and 1,536 new positions from the synthetic tool-return fixture. The [public prompts](../../scripts/fresh_pass_cases.py) were available to the server only after the configuration was locked.

`PC61` logs a speculative verification entry, including actual rollback distance, replay status and whether a sampler copy was taken. `PC64` logs every generation batch including single-token steps. Width excludes the target anchor, so a zero-width batch evaluates one position. A correction-only step has `follow=1`. `PC65` logs cumulative Q2 counts every 250 eligible layers. The last log is a lower bound. Timed runs must have `checked=0`. Neither absolute paths, source activations, saved sessions nor generated text are part of these receipts.

**Build caveat.** The staged model source used the historical candidate-block guard. Its SHA-256 after applying the layout patch was `633027d8ee1f3a1f76de7157993d55138bb3057ca651412f55e60546aad09943`. The corrected public source is `55af14f1699311b5709ada98840000e4c8432112420eb6ffdfbf1e9ac1228601`. The public build instructions distinguish both. No corrected-build performance is inferred from the archived numbers.

## Offline evidence

[Recompute the CPU checks](../../analysis/pass_cost_cpu.py) and [audit gaps in the earlier streams](../../analysis/burst_audit.py). All CPU data are from a Core i5-1135G7 using GCC 16.2 on Windows. These are independent from the S4000 sessions.

* [Four-snapshot cases](states/four.csv) cover 31 prompt lengths, five model fixtures and four supported distances. A separate negative check attempts a fifth removal and a second pending removal. `post_values_changed` refers to the clean prefix. `ref_values_changed` compares a differently batched checkpoint replay.
* [Layout grid](states/five.csv) records 43 prompt lengths, five fixtures, two layouts and five distances. Count each initial state once per fixture and prompt, regardless of the five subsequent rollback choices. `layout=0` is normal depth five. `layout=1` keeps the four-position prefill convention. Each is compared with depth four. `poison_diff` checks dependence on a different rejected suffix. `pending_diff` checks an immediate save and reload.
* [Synthetic server streams](states/streams.csv) contain hashes and counts for 48 inputs, each evaluated under eight policies. Seeds, alphabets, lengths and mode choices are in [the driver](../../experiments/pass-cost/check-streams.py). Each stream delivered 96 generated tokens. These data test token equivalence and total positions on intentionally small random models. The timing of these fixtures is excluded.
* [Single worker](micro/single.csv) and [four workers A](micro/team-a.csv) and [B](micro/team-b.csv) record paired nanosecond clocks. `first=0` means the control ran first. Within each case compute the median of baseline time divided by candidate time, then report the median across cases. All shapes and both alignment offsets remain in the four-worker tables. Faster cells do not represent a model-wide speedup.
