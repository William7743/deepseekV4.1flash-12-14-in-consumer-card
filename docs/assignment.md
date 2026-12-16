# Balancing expert work within one process

A larger GPU share can leave the CPU waiting at the end of an operation. We compared four caps in the same process with a 3,450-entry GPU cache, two draft tokens and the same two prompts. The cap limits how many routed position/expert pairs are eligible for GPU assignment within a projection, rounded to a whole number. An expert must already be present. All occurrences of a selected expert in the batch stay together. This percentage is neither the fraction of layers offloaded nor the fraction of VRAM used.

| GPU cap | Extra residency check | Median ITL | Gap P95 | Median rate | Storage reads |
|---|---|---:|---:|---:|---:|
| 40% | Off | 96.21 ms | 351.98 ms | 10.50 tok/s | 1.759 GB |
| 54% | Off | 83.85 ms | 194.44 ms | 12.01 tok/s | 0 GB |
| 67% | Off | 85.65 ms | 198.25 ms | 11.72 tok/s | 0 GB |
| 78% | Off | 88.97 ms | 205.55 ms | 11.28 tok/s | 0 GB |
| 54% | On | 84.07 ms | 194.49 ms | 11.91 tok/s | 0 GB |

We retained **54%**. The 40% trial incurred additional storage reads. The difference between 54% and 67% is small and based on only four requests per setting. These results support a local choice, with no portable optimum implied.

## Method

Three X/Y pairs primed the process at 54%. One X/Y pair was then sent for each setting in this order — 40, 67, 54, 78, 54 with the extra check. We repeated that sequence in reverse, with all requests in the same process. We verified the 26 generated hashes against the two reference outputs. The analysis excludes the six primers. Process read counts cover the entire request, including prefill. P95 pools 124 text gaps per setting.

The optional diagnostic uses Linux `mincore` on one 4 KiB page near the center of an otherwise CPU-assigned expert matrix. If that sample page is absent and the expert is present on the GPU, all its occurrences may exceed the nominal cap and execute on the GPU. The page sample is a heuristic. It did not yield a convincing benefit in the hot comparison and is omitted from the default build.

## Audit and repeat

Run `python3 analysis/assignment.py` to recompute the [recorded sweep](../measurements/caps.jsonl). The standard release accepts `S4_SPLIT_PERCENT=54` at launch. For a single-process sweep, make a separate copy of the experiment checkout and apply the optional [diagnostic patch](../hybrid/residency.patch) there. The large model files can remain in the same location.

```bash
git apply --check hybrid/residency.patch
git apply hybrid/residency.patch
bash hybrid/compile.sh
export S4_LOCAL_SWEEP="$PWD/results/assignment"
mkdir -p results
printf '54 0\n' > "$S4_LOCAL_SWEEP"
PORT=18082 bash scripts/serve.sh hybrid
```

In a second terminal in that checkout, run the following against the isolated server.

```bash
export S4_LOCAL_SWEEP="$PWD/results/assignment"
out="$(mktemp -d "$PWD/results/trial.XXXXXX")"
python3 scripts/bench.py --port 18082 --rounds 3 --out "$out/primers.jsonl"
n=0
for policy in '40 0' '67 0' '54 0' '78 0' '54 1' '54 1' '78 0' '54 0' '67 0' '40 0'; do
    n=$((n + 1))
    printf '%s\n' "$policy" > "$out/policy"
    mv "$out/policy" "$S4_LOCAL_SWEEP"
    python3 scripts/bench.py --port 18082 --rounds 1 --out "$out/$n.jsonl"
done
```

Keep the policy file private. The diagnostic reads it at layer zero of each forward and aborts on invalid or absent input. The original runner kept one HTTP connection and sampled server reads before and after each request. This manual variant opens a connection per pair. Stop the diagnostic process and restore the original release before serving other workloads.
