# What changed the first reply?

These are optional measurements on a dedicated test server. The [main protocol](../README.md) uses the balanced profile without instrumentation. Build each variant in an isolated copy. Export the same `FIRST_USE_VARIANT` for the device build and for the server. Keep software, files, client port and long fixture fixed. Stop the test server before switching builds.

## Memory placement

| Variant | GPU index history | Shared expert budget at the first joint plan | Scan |
|---|---|---|---|
| `base` | On | Keep initial allocation | Off |
| `balanced` | On | 54 | Off |
| `tier-gpu` | On | Keep initial allocation | On |
| `tier-cpu` | Off | Keep initial allocation | On |
| `tier-distinct` | On | Zero | On |
| `tier-mix` | On | 54 | On |
| `tier-early` | On | Exchange tiled weights during the first long prefill, then aim for zero | On |

Use the 2 GiB prompt-cache setup. First run `L,L,L` and then `d01,L,d05,L,d09,L` with the [client](../../../scripts/first_trials.py). Stop the process after its last request. The tier builds call the scanner once at response finalization. It reads only counters. Its cost appears in the HTTP body time, so compare decode rates within this group. Do not mix scanned body times into the primary comparison.

```bash
python3 experiments/first-use/diagnostic/tier_export.py "$LAB" > "$LAB/tiers.csv"
python3 analysis/tier_report.py tier-gpu tier-cpu tier-distinct tier-mix tier-early
```

The first command uses the local server log and request files under `$LAB`. The second recomputes the published archive. Each index row is 128 half-precision values. The main model KV remains on the CPU for all of these tests. For fully loaded expert triplets the scan uses Linux `mincore` on whole interior pages of the source file. This reports file-page residency at that instant. It does not imply private process ownership or measure all shared memory. It excludes boundary pages, the draft, temporary buffers, unrelated processes, storage capacity and main KV. In particular, zero duplicate interior pages is a narrow observation about these immutable matrices. The experiment did not implement the full [XPool KV serving system](https://arxiv.org/html/2612.05921v2).

## Read and compute overlap

Export `FIRST_USE_VARIANT=overlap`. After applying the main runtime patch, before the CPU build, run the following command.

```bash
bash experiments/first-use/diagnostic/instrument.sh "$src"
```

Continue with the regular CMake and device builds. This variant reconstructs the earlier three-task calibration. It uses 3,450 GPU positions, a 1,104-projection buffer and no RAM prompt cache. Run it with `PRIVATE_TRACE_DIR` set to a new absolute directory owned by the experimenter. Keep raw clocks outside Git. Start the server as in the main protocol. This diagnostic deliberately uses an unrelated coding warm-up. It cannot establish first-ever coding speed.

```bash
trace_phase() {
    python3 scripts/first_trials.py --pid "$PID" --port "$PORT" --mode ol1 \
        --slot "$SNAP" --cases "$CASE" --epoch "$1" --schedule "$2" \
        --out "$LAB/$3.jsonl" --private-windows "$PRIVATE_TRACE_DIR/$3.windows"
}
trace_phase 1 C,C,C begin
trace_phase 10 L,L,L learn
SEQ=d01,L,d05,L,d09,L
echo 0 > "$PRIVATE_TRACE_DIR/toggle"
trace_phase 20 "$SEQ" off1
echo 1 > "$PRIVATE_TRACE_DIR/toggle"
trace_phase 40 "$SEQ" on1
trace_phase 60 "$SEQ" on2
echo 0 > "$PRIVATE_TRACE_DIR/toggle"
trace_phase 80 "$SEQ" off2
kill -TERM "$PID"
wait "$PID"
cat "$PRIVATE_TRACE_DIR"/{begin,learn,off1,on1,on2,off2}.windows > "$PRIVATE_TRACE_DIR/windows"
python3 analysis/overlap.py "$PRIVATE_TRACE_DIR/timeline.bin" "$PRIVATE_TRACE_DIR/windows" > "$LAB/spans.csv"
```

Timing uses a shared monotonic clock on one host. The observer records the direct reads issued by the fused gate/up path (including down weights requested early) and CPU dot-product chunks. For each complete layer inside the stream window the analyzer merges intervals separately for reads and computation before taking their intersection. This prevents counting a 1 ms delay on four workers as 4 ms. Read-call durations are neither device-busy time nor a direct speedup estimate. The scanner excludes partially intersecting layers and prefill. Verify response hashes before comparing schedules.

## Operator time budget

Use `FIRST_USE_VARIANT=cycles`, run the same instrumentation command on another fresh source tree, then compile and launch with another private trace directory. This profile reconstructs a 2,800-expert startup and a 1,098-frame ring. Run an uninstrumented `L,L,L` on this process, then run the commands below.

```bash
python3 scripts/first_trials.py --pid "$PID" --port "$PORT" --mode port1 \
    --slot "$SNAP" --cases "$CASE" --epoch 10 --schedule d01,L,d05,L,d09,L \
    --out "$LAB/exposure.jsonl" --meter-dir "$PRIVATE_TRACE_DIR"
kill -TERM "$PID"
wait "$PID"
python3 experiments/first-use/meter_summary.py "$PRIVATE_TRACE_DIR/nodes.bin" \
    "$LAB/exposure.jsonl" --epoch 10 > "$LAB/meter.csv"
```

The meter times graph execution on worker zero, including waits. It checks verification and draft counts against the response counters. An unproposed final token still costs a target step. Draft position zero in the CSV labels a graph without a target routed tensor. It does not mean that the draft generated zero tokens. The [time-budget report](../../../analysis/first_report.py) reports a counterfactual in which recorded main routed spans take zero time and everything else stays fixed. It is neither a measured throughput number nor a hardware limit.

## Other probes

* `check-cta.mu` compares MUSA Q8 launch shapes. `check-store8.mu` changes the output stores of the older reduction. `check-store2.mu` compares 64- and 128-thread Q2 blocks, including gathers of the original lane-zero results. Use the adaptive device sources in the include search path before applying the first-use changes. Run one executable at a time with no serving process on the GPU. The shipped code uses the gathered write only for Q2 down projections.
* `stripes.c` is an isolated, read-only storage microbenchmark. Compile with `gcc -O3 -fopenmp`. Pass an immutable target shard larger than 8 GiB on the same filesystem. It compares equal byte counts and verifies a sample from each split. It does not measure model speed.
* `suffix.patch` and `e20_suffix.h` are an independent trial on the adaptive speculative source. The code suggests tokens from a matching suffix of the current text only. The target verifies them normally. The screen used a minimum match of six tokens and greedy sampling. Only one block was proposed this way across the three development cases. This trial is excluded from the selected build.
* The test artifact tree contains only relative timings, counts and digests. Keep server logs, per-token route records, trace binaries, snapshots, prompts from private applications and model files in the private lab.
