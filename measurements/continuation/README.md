# Reading the 17 December continuation measurements

Use [the report](../../docs/continuation.md) for methodology and [the build guide](../../experiments/continuation/README.md) to repeat the experiment. Run `python3 analysis/continuation_report.py --json` from the project root to recompute the paired and deployed metrics. Every time ending in `_ns` in the HTTP records is in nanoseconds relative to the start of that request. The separately recorded restore time is repeated on both records of a trial. Count it only once.

| Path | Meaning |
|---|---|
| `live/confirm.jsonl` | Five consecutive pairs through the fixed guarded service. Trial 0 is the first pair. Trials 2–4 form the zero-read window. |
| `live/restore.json` | Verified restore after the final request. The local slot contents are private. |
| `guarded/long.jsonl` | Two matched pairs per index with 132,159 positions reused. First three preparation trials are in `warm.jsonl`. |
| `guarded/return.jsonl` | The driver stopped after the first pair because the second request reused 132,223 positions. `after-switch.jsonl` contains two diagnostic trials, then `confirm.jsonl` measures the new cache state. |
| `release/release.jsonl` | Four matched pairs per index with the wide policy. `warm.jsonl` includes the first requests and the mode 255 shadow check. |
| `diagnostic/` | Wide instrumentation build. `control` compares 0 and 127. `panel` compares 63 and 127. `xy`, `coding` and `prefix-*` cover independent workloads. `init`, `shortstart`, `codestart` and `pre-*` are setup, and `profile` enables operator timing. |
| `agentx/` | Native AIPerf 0.15.0 summary metrics per run. Each fixed run checks the warm-up and both profiling requests. `*-setup` are separate. The five exploratory `unpinned` summaries had no hash check. The first has no process I/O reading. |
| `operators/` | Aggregates for the traced requests. `frames` is the number of recorded graphs. Subtotals include operations taking at least 3 μs and the observed waits. |
| `stages/` | Early screening, unselected variants and diagnostics. `prior-service` is the previously running process. It has different answers. Do not use it as a paired baseline. |
| `widths/` | Draft limits 2–5, or 2–4 for X/Y. Here `mode` means proposal count. `warm` and `seed-*` are preparation requests. |
| `checks/` | Operator-only trials and redacted fixture checks. No performance claim uses only a microbenchmark. |

## Stage codes

- **Selected keys** uses mask bits 1 and 2. **Mirror** adds bits 4, 8 and 16. **Sparse** also adds 32. **Looped** adds 64 with the slow first integrated kernel. **Unrolled** uses the corrected kernel for 64. Trace and setup files are separate.
- **Experts** records a placement target in bits 8–14 of the integer mode. The percentage is `(mode >> 8) & 127`, with 0 retaining 54. The high bits select the optional projection launch variant. For example 49,983 combines mask 63 with 67% and the 64-thread output projection. These codes belong to a diagnostic build. The published service only accepts 0–255.
- **Compiled attention checks** use positions, visible keys, forward/reverse pass, variant, reserved, unequal FP32 outputs, total outputs and median μs. Variant 0 is the previous implementation and 1 the initial panel. Variants 2 and 3 use panels of 8 and 16 keys. The three files apply no, partial or full explicit unrolling to variants 2 and 3.
- **Device checks** use `diff` or `bad` for unequal output counts. In `q-pair.csv`, 0 is the original 128-thread expert kernel, 1–2 change the block size, 3–6 and 12 use unpaired output variants, 7–11 group repeated slots. In `att-gpu.csv`, −1 is the CPU reference. In `dense-*.csv`, 0 is the original kernel and 1–26 vary tile size, writes and loop expansion. The first dense harness lacked a stream-ordering fence and failed a self-comparison. Only the two corrected passes are provided for kernel comparisons.
- **Tool fixtures** preserve only digests, token and validation counters. A false `valid` field in the edit check means that the tool name did not match the expected next action.
