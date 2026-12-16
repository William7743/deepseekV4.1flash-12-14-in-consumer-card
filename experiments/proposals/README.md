# Single-slot DSpark proposal experiment

The [client study](../../docs/decode-proposals.md) uses the [decode build](../decode/README.md) and the [muPTI procedure](../mupti/README.md). Its [diagnostic patch](diagnostic.patch) is for a separate lab build only. Keep the production library unchanged.

1. Prepare the pinned patched llama.cpp source used by the tensor server. Apply `diagnostic.patch` in that checkout, rebuild `llama-common` and verify the running server mapped the rebuilt library. Use one sequence and the anchor-first BF16 DSpark model. Use the existing marker build to record muPTI activity only when requested.
2. Set `S4_WIDTH_PATH` to a local file writable only by the experiment owner and containing `2`. Set the server's `--spec-draft-n-max` to 5. Keep greedy sampling, 14 threads, a 67% target for routed positions, a 60% query split, 80% Engram rows and the existing projection replay for target widths 2 and 3. This build reserves five draft positions even with fewer proposals selected. A fresh fixed-cap server is a separate check.
3. With the slot idle, write each mode to a temporary file in the same directory and rename it onto the control file. For a short round run [bench.py](../../scripts/bench.py) once with `--rounds 1` for X then Y. For coding use [extended.py](../../scripts/extended.py) with the same arguments. Provide the loopback port, server PID and a different output path each time. Verify the `WIDTH begin` line per prompt. The full order and held-out warm-ups are in [decode_proposals.py](../../analysis/decode_proposals.py).
4. Modes 1 through 5 set a fixed proposal count with the confidence threshold disabled. Mode 11 proposes three after two fully accepted steps in a row and two otherwise. Mode 12 requires one full acceptance. Mode 14 advances from two to three to four on consecutive full acceptances. Reset at every request. These are independent of prompt identity. The patch also contains unused experimental controls. It overrides configured draft settings and must never be installed as the default.
5. Enable recording only for rounds 28, 30 and 32. Immediately follow each with the same setting and recording disabled. Keep the transition replies separate. Compare the captured request against its client output hash and counters. The recorder reported no dropped or erroneous events. The raw files remain private. Published rows use durations and counts only.

## Recompute the trace summaries

For capture 8 the final prefill graph and a full verification both have 4 positions. Skip all six prefill / feature graphs before filtering by width. For the complete cycle export retain every post-prefill triple, including the final short verification. The expert script counts stream synchronization calls that begin inside the routed operators. Device intervals are clipped to the corresponding host span. The field `paired_intervals` counts host spans containing at least one tensor kernel and a synchronization call. It does not count gate/up fusions.

```bash
# From this repository's root with run-7 through run-9 CPU and GPU TSV pairs under $RAW
for n in 7 8 9; do
    base="$RAW/run-$n"
    python3 experiments/mupti/read_trace.py "$base" --width $((n-4)) --skip-frames 6 --csv "trace-$n.csv"
    python3 experiments/mupti/cycles.py "$base.cpu.tsv" "cycles-$n.csv"
    python3 experiments/mupti/expert_waits.py "$base" "expert-waits-$n.csv" --width $((n-4))
done
```

The public [per-graph files](../../measurements/mupti/) and [client records](../../measurements/decode/proposals/) suffice for offline verification.

```bash
python3 analysis/decode_proposals.py
python3 -m unittest discover -s analysis
```
