# Measurement index

[Interpretation](../../docs/routed-flow.md) · [Build guide](../../experiments/routed-flow/README.md) · [Primary plan and exact order](frozen45.json)

## Recompute the claims

Run in the repository root with Python 3.10 or later. The only optional dependency is Matplotlib for the chart.

```bash
python3 analysis/routed_flow.py
python3 analysis/routed_wide.py
python3 analysis/routed_development.py
python3 -m unittest discover -s analysis -p 'test_routed_flow.py'
python3 analysis/plot_routed_flow.py
```

| Paths | Purpose |
|---|---|
| `v1xbase` … `v4xbase` | Previous release, one question per server |
| `v1xnew` … `v4xnew` | Candidate with the original draft limits, one question per server |
| `v1xwide` … `v4xwide` | Separate predeclared five-proposal sensitivity runs, executed after the paired comparison |
| [session-checks45.json](session-checks45.json) | Context and draft restore counts for the eight primary processes |
| [final-flow.json](final-flow.json) | Run order and integrity checks after the twelve processes completed |
| `proof35a`, `proof36a`, `proof40a`, `verify41a`, `verify44a`, `proof47a` | In-model reference recomputation. Exclude from performance estimates |
| `ref35a`, `test35a`, `assist36a`, `pair36a` | Per-expert scheduling, workers assisting and an optional pairing experiment on development data |
| `span37a`, `lens43a` | Instrumented timings for development questions, including instrumentation overhead |
| `four38a`, `price38a`, `park40a`, `delay40a`, `lift41a`, `wide41a`, `swzero41a` | Four proposals, a latency-based policy, worker parking, shared-branch scheduling and width controls |
| `copy42a`, `input42a`, `pack44a`, `merge47a` | Extra device copies, CPU Q8_K packing and integrated dense overlap with the ordered expert reduction |
| `five48a`, `basecap48a`, `rs49a` | Wider draft, raised configuration ceiling with four actual proposals, and the rollback diagnostic |

Each run contains a learning phase and an exposure phase. A long pair shares a trial number and a restore time. Use the **second** row's `through_body_ns` to time a complete return. Counting each row’s restore separately would double-count. The fourth primary group also has two independent synthetic inputs in `append.jsonl`. Per-request receipts retain the prompt and response digests, usage, relative clocks and byte counts. There are no text completions, raw KV data, API credentials or private filesystem paths in the receipts.

The primary audit compares 24 warm-ups, four new coding requests, eight following long responses and two appended tool probes. It rejects mismatched text, workload, payload, usage, cached tokens, events and draft counters. Report performance for the exposure phase separately from warm-up. The sensitivity audit allows different coding draft counts, records each mismatch and suppresses a ratio on any mismatch. It has no rollout authority. In the development measurements `u01` and `u02` were already public and used for tuning. Their speeds cannot count toward the unseen target.

## Isolated data

* [Layer paths](micro/spans37.csv) record elapsed microseconds. Observations overlap. Adding CPU and device time overstates wall time.
* [Graph operators](micro/operators43.csv) use the graph leader's clock. The paired output projections and query projection are subsets of dense operation time. The 4,993-node group includes the first slower small graph.
* [Q8_K packing](micro/check44.csv) reports nanoseconds per row after comparison of 65,536 blocks. Variant zero is the original encoder. [Read timing](micro/shards46.csv) reports elapsed microseconds at three group sizes with 16 repetitions and rotating split order.
* [Panel sweep](micro/bench39.csv) has no header. Its fields are verification width, visible positions, repetition order, variant, status, mismatches, compared elements and median microseconds. Variant zero is the control.
* Fault counts and cgroup CPU deltas are separate diagnostics. CPU windows cover first text through return from the HTTP reader. They can exceed the text-only decode window.
