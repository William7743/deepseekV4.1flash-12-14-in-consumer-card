# First code request in a fresh process

[Results and limits](../../docs/switch-intervals.md) · [Run order and fingerprints](../../measurements/switch-intervals/frozen34.json) · [CPU and GPU sources](fingerprints.txt)

## Inspect the published measurements

The analysis uses Python 3.10 or newer and the standard library. The experiment was checked on one 48 GiB MTT S4000, MUSA 5.2 and two Xeon Gold 6430 sockets. The instance's CPU quota was 15 cores with a 100 GiB memory limit. A worker count specifies the size of a parallel team. It does not increase the cgroup quota.

```bash
python3 analysis/switch_intervals.py
python3 analysis/twin_kernel.py measurements/switch-intervals/micro/pair32.csv
python3 -m unittest discover -s analysis -p 'test_switch_intervals.py'
python3 -m unittest discover -s analysis -p 'test_twin_kernel.py'
```

## Build the reference and candidate

Use the same six 1214 Q2_K_S shards, the same DSpark GGUF, tokenizer and one-slot server in separate installations. Build the reference from the [previous instructions](../lookahead/README.md#build-the-two-servers). For a second copy, follow those instructions up to and including the host-side `experiments/lookahead/apply.sh`. Use an independent build directory configured with the same MUSA and AMX options. From the project root apply the additional checks and changes.

```bash
set -euo pipefail
umask 077
export MUSA_HOME=/usr/local/musa
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
export BUILD_DIR
bash experiments/switch-intervals/apply.sh "$src"
cmake --build "$BUILD_DIR" --target llama-server -j 8
RESIDENCY_BUILD=first-use FIRST_USE_VARIANT=balanced \
  S4_BUILD_AGENT_PREFILL=1 S4_BUILD_AGENT_PANELS=1 S4_BUILD_LOOKAHEAD=1 \
  S4_BUILD_SWITCH=1 S4_CHECK_PAIRS="$LAB/pair32.csv" \
  bash experiments/residency/build-device.sh "$PWD/tensor/libs4agent-prefill.so"
python3 analysis/twin_kernel.py "$LAB/pair32.csv"
```

Set `LAB` to an existing absolute private directory outside the checkout. Both output paths must be new. The optional pairing check uses synthetic device and mapped-host output buffers. No raw model data is required for this check.

Use one server at a time. Set `MODEL`, `DRAFT`, `BUILD_DIR` and `SLOT_DIR` to the intended files and directories. The CPU range below is specific to the second socket on our measured host. The loopback port has to be free. A restore replaces slot zero, so the client must point to a disposable process.

```bash
export MODEL DRAFT BUILD_DIR SLOT_DIR
export CPU_LIST=32-63 PORT=18082
# Candidate period
bash experiments/switch-intervals/serve.sh
# Control period in its own installation, after stopping the candidate
bash experiments/lookahead/serve.sh
```

The measured candidate used 18 CPU workers, `GOMP_SPINCOUNT=2200`, 3,030 startup expert triplets, 3,450 slots in total, the shared branch enabled and the main query projection split at 11,472 rows. The reference used 14 workers, the default OpenMP spin setting, 2,730 startup triplets and 19,664 main query rows. The sparse indexer keeps its old calculation. The context is configured for 1,048,576 tokens. Both installations use the same 4/2 draft limits and 2 GiB prompt cache.

For diagnostics only, `INTERVAL_MODE=paired` enables the two-position expert kernel. `INTERVAL_MODE=check` enables it and checks both paired and shared results against the earlier operations. Keep these modes out of a timed comparison. Pairing passed the numerical checks but did not consistently reduce client latency.

## Reproduce a period

Generate the [long snapshot, request archive and synthetic suffixes](../lookahead/README.md#make-the-inputs). Set `SNAP` to the 132,270-token snapshot, `CASE` to the matching long archive, and `PID` to the process being measured. Each line below represents one **new** server process. A single process serves a single coding problem. No coding warm-up is permitted in this comparison.

| Order | Period | Build | Coding task | Extra inputs after the long return |
|---:|---|---|---|---|
| 1 | u1xbase | Reference | u01 | — |
| 2 | u1xnew | Candidate | u01 | — |
| 3 | u2xnew | Candidate | u02 | — |
| 4 | u2xbase | Reference | u02 | — |
| 5 | u3xnew | Candidate | u03 | — |
| 6 | u3xbase | Reference | u03 | — |
| 7 | u4xbase | Reference | u04 | 256 and 1,536 |
| 8 | u4xnew | Candidate | u04 | 256 and 1,536 |

Use a separate shell with `PERIOD` set to one row. The CPU sidecar requires Linux cgroup v2 and the CPU controller. On another platform omit the quota option and use the pairwise comparison tool. The archived plan identifies this experiment only. Use a fresh plan and directory for new measurements.

```bash
set -euo pipefail
umask 077
[[ "$PERIOD" =~ ^u([1-4])x(base|new)$ ]] || exit 2
question=u0${BASH_REMATCH[1]}
dest="$LAB/$PERIOD"
mkdir "$dest"
run_phase() {
  local options=()
  if [[ "$3" != append ]]; then options=(--quota "$dest/$3.quota.csv"); fi
  python3 scripts/first_trials.py --pid "$PID" --port 18082 --allow-ram-cache \
    --slot "$SNAP" --cases "$CASE" --append-file "$LAB/append.private.json" \
    --mode "$PERIOD" --timeout 450 --epoch "$1" --schedule "$2" \
    --out "$dest/$3.jsonl" --faults "$dest/$3.faults.csv" "${options[@]}"
}
run_phase 1 L,L,L learn
run_phase 10 "$question,L" exposure
if [[ "$question" = u04 ]]; then run_phase 35 A256,A1536 append; fi
```

Check two independent periods with `python3 analysis/schedule_pairs.py --require-drafts "$LAB/u1xbase/exposure.jsonl" "$LAB/u1xnew/exposure.jsonl"`. The final experiment compares request digests, output digests, usage, draft counters and cached-token counts. The server's template, tokenizer and generation settings must match. No cross-process filesystem cache purge is used.
