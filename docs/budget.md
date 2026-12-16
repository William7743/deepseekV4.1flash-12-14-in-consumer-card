# What would 70 tokens/s take?

The current single-stream two-token DSpark path can emit **at most three verified output tokens per verification step**. At 70 tokens/s the whole step would have to finish in at most 42.86 ms even with perfect acceptance. The sampled target graph alone averaged **166.39 ms**. The result motivates reducing the time in both routed and dense operators.

## One measured reply

We used the last Y request of the alternating diagnostic sequence `staged-xy` in [the timing data](../measurements/hybrid.jsonl). The server recorded zero additional process storage reads during decode. The request produced 32 tokens. There were 13 draft invocations, 26 candidates and 18 accepted candidates. With one target token per step, 13 + 18 accounts for the 31 intervals after the first output.

| Work per step | Mean elapsed time |
|---|---:|
| Target routed expert projections | 60.64 ms |
| Target Q and output B, output A and shared expert projections | 56.05 ms |
| Target flash attention | 10.41 ms |
| Remaining target operations and their synchronization | 39.29 ms |
| **Target subtotal** | **166.39 ms** |
| Draft graph | 17.31 ms |
| Auxiliary graph | 1.22 ms |

The instrumented CPU graph recorded elapsed time around each dispatched operation on worker zero, including its waits. This includes GPU execution visible at that synchronization point. Adding independent GPU times would double-count overlapping work. The target subtotal is the sum of the first four rows before rounding. The 13 groups accounted for 2,403.89 ms of the client's 2,449.37 ms interval. Client scheduling, operations between graphs and measurement overhead also consume time.

Holding the measured target time fixed, granting every candidate and removing all other costs gives 3 / 0.166385 = **18.03 tokens/s**. This conditional estimate applies only to this observed path. A different verification width, engine, workload, model layout or hardware can change the target time. The calculation does not establish a physical limit for the S4000.

## Audit the calculation

```bash
python3 analysis/budget.py
python3 -m unittest discover -s analysis -p 'test_budget.py'
```

The test parses the [39 consecutive graph records](../measurements/verify-trace.txt) and compares all fields to [the per-step CSV](../measurements/verification.csv). Graph end timestamps are relative to the first captured graph. Durations are stored in microseconds. Each entry uses the form `operator:call_count:elapsed_us`.

For an independent diagnostic build, apply [the optional instrumentation](../hybrid/instrument.patch) after the hybrid build. Keep the benchmark build separate if comparing absolute performance. With the source at `vendor/llama.cpp` and the build at `build`, run from the experiment repository root.

```bash
git -C vendor/llama.cpp apply --check "$PWD/hybrid/instrument.patch"
git -C vendor/llama.cpp apply "$PWD/hybrid/instrument.patch"
cmake --build build --target llama-server -j 6
mkdir -p results
export S4_CPU_TRACE="$PWD/results/operators-$(date +%s).txt"
bash scripts/serve.sh hybrid
```

In a second terminal run the four-round client from [the hybrid guide](hybrid.md), then stop the server. Inspect the last reply's counters and the graph order before using `python3 analysis/budget.py --trace <file> --steps 13`. The parser deliberately accepts only the pinned build's three-graph signature of 382, 4,993 and 25 nodes. A different final prompt or a short last draft can change that sequence. The archived diagnostic used direct library linkage and the earlier small-batch implementation. Timing values can vary after rebuilding.
