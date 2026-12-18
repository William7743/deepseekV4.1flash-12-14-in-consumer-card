# Reproduce the single-user comparison

The [client results](../../docs/routed-flow.md) and [public timing receipts](../../measurements/routed-flow/README.md) cover DeepSeek V4.1 Flash 1214 Q2_K_S on one 48 GiB MTT S4000. This patch assumes Linux on an AVX-512/VNNI x86 host, one active model and one CPU graph at a time. Tests used MUSA 5.2, GCC 11, 100 GiB host memory and a quota of 15 CPU cores. The CPU affinity range is specific to the measured host.

## Build

Use the [previous build guide](../switch-intervals/README.md#build-the-reference-and-candidate) including all earlier patches and the identical pinned upstream revision. Keep the control build and the candidate in separate checkout and build directories. For the candidate, stop after the previous host patch and before recompiling. The original source tree goes in `SRC`, the CMake output in `BUILD_DIR`. Run these commands from the project root.

```bash
bash experiments/routed-flow/apply.sh "$SRC"
# Only for an independent exploratory build, before compiling the host
# bash experiments/routed-flow/apply.sh "$SRC" five
cmake --build "$BUILD_DIR" --target llama-server -j 4
export BUILD_DIR MUSA_HOME
RESIDENCY_BUILD=first-use FIRST_USE_VARIANT=balanced \
  S4_BUILD_AGENT_PREFILL=1 S4_BUILD_AGENT_PANELS=1 \
  S4_BUILD_LOOKAHEAD=1 S4_BUILD_SWITCH=1 S4_BUILD_ROUTED_FLOW=1 \
  bash experiments/residency/build-device.sh "$PWD/tensor/libs4agent-prefill.so"
```

Use a new path for the library. The applied source files must match the [host and device hashes](fingerprints.txt). The [optional five-position changes](five-fingerprints.txt) apply **after** this host patch. These modify the speculative controller and widen the MXFP4 route table to fifteen entries. The five-position experiment uses a fixed width. The alternative acceptance controller in the patch is a development probe.

## Run

Set `MODEL`, `DRAFT`, `SLOT_DIR`, and `BUILD_DIR` as in the prior guide. Use the identical six shards and draft checkpoint. Run only one server at a time. Restoring replaces slot zero, so point the client at a disposable instance. The serving endpoint stays on loopback.

```bash
export MODEL DRAFT SLOT_DIR BUILD_DIR MUSA_HOME
export PORT=18082 CPU_LIST=32-63
bash experiments/routed-flow/serve.sh
```

* Run the control with the previous installation's `experiments/switch-intervals/serve.sh`.
* Use `ROUTED_FLOW_MODE=check` on the candidate to recompute routed outputs, expert sums and dense projections and compare them byte for byte. Verification does extra work. Never time this mode as the candidate.
* Use `ROUTED_FLOW_MODE=five` only on the independent five-position build. Recheck response equivalence. The maximum draft size also affects rollback state. This profile changed a greedy development answer.

The measured profile keeps 18 CPU workers, `GOMP_SPINCOUNT=2200`, 3,030 startup expert triplets out of 3,450 GPU slots, main Q projection split at 11,472 rows, a 2 GiB prompt cache, and 1,048,576 configured positions. The four-proposal limit applies to coding-sized requests below 4,096 input tokens. Long requests retain two. The routed changes require a previously observed long conversation. A cold code-only process exercises a different path.

## Client periods

Use the [same long snapshot, archived requests and synthetic suffixes](../lookahead/README.md#make-the-inputs). `SNAP` identifies the 132,270-token snapshot. `CASE` identifies the corresponding long archive. Set `LAB` to a private absolute directory outside the repository, `PID` to this server and `PERIOD` to a single entry below. Restart the server for every period. Leave the OS page cache in place. Each server sees a new coding request exactly once, after the long sequence. Stop it before starting the next period.

| Order | Coding question | Processes in order |
|---|---|---|
| 1–2 | Python, merge sorted inputs | `v1xbase`, `v1xnew` |
| 3–4 | Rust, count equal runs | `v2xnew`, `v2xbase` |
| 5–6 | Go, increasing segment | `v3xnew`, `v3xbase` |
| 7–8 | TypeScript, group scores | `v4xbase`, `v4xnew` |
| 9–12 | Exploratory only | `v4xwide`, `v3xwide`, `v2xwide`, `v1xwide` |

```bash
set -euo pipefail
umask 077
[[ "$PERIOD" =~ ^v([1-4])x(base|new|wide)$ ]] || exit 2
question=v0${BASH_REMATCH[1]}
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
if [[ "$PERIOD" = v4xbase || "$PERIOD" = v4xnew ]]; then
  run_phase 35 A256,A1536 append
fi
```

Validate the eight primary periods with `python3 analysis/routed_flow.py --data "$LAB"`. Linux cgroup v2 with the CPU controller provides the optional quota measurements. Omit that flag if unavailable. The questions are now public. For a new unseen evaluation, freeze new questions, binaries and run order before loading the questions. The exploratory audit reads its run order from the frozen manifest.

## Isolated checks

```bash
gcc -O3 -march=native experiments/routed-flow/check44.c \
  "$BUILD_DIR/bin/libggml-base.so.1" -lm -o "$LAB/check44"
LD_LIBRARY_PATH="$BUILD_DIR/bin:${LD_LIBRARY_PATH:-}" "$LAB/check44"
```

The Q8_K check uses synthetic inputs and the compiled reference encoder. The optional `read46.c` probes read-only direct I/O. Compile with GCC and `-O3 -fopenmp`. Its sole argument must point to a regular local file of at least 32 GiB that supports direct reads. Use a quiet test host. Its small experiment covers the whole read and OpenMP dispatch cost, including changes in worker count. It does not write to that file.
