# First coding request after a long conversation

[Measurements and interpretation](../../docs/first-use.md) · [Data inventory](../../measurements/first-use/README.md) · [Source checksums](fingerprints.txt)

This is a Linux research build for one dedicated S4000, one target, one draft, one slot and one active graph at a time. The token stream still comes from llama.cpp. The client sends ordinary streaming chat requests. No prompt text, completion text or future route is part of the placement policy.

## Recompute published results on a CPU

Run in the experiment repository root with Python 3.10 or newer. The aggregate tools use the standard library. Matplotlib is optional for regenerating the chart.

```bash
python3 analysis/first_report.py
python3 analysis/first_report.py --section development
python3 analysis/first_report.py --section overlap
python3 analysis/first_report.py --section cycles
python3 analysis/tier_report.py tier-gpu tier-cpu tier-distinct tier-mix tier-early
python3 -m unittest discover -s analysis
python3 -m unittest discover -s scripts
```

The main report checks the file and payload hashes against the [locked protocol](../../measurements/first-use/heldout/plan.json), checks the primer and all 12 paired coding responses, and preserves the two long continuation positions. A rate below 31 is a measured outcome. Changed content or a mismatched reference prevents a valid comparison. Each raw file retains its own trial numbers. Cross-period numbering exists only inside the report.

## Build two installations

Use two clean source trees and independent build directories. Read [the host and model prerequisites](../../docs/reproduce.md) and the [adaptive build order](../adaptive/README.md#build-in-a-separate-installation). Use the pinned llama.cpp source `1f073164f92910765f9d4bbb1813af7b911f0d12`. Use the same 1214 Q2_K_S six-shard target and DSpark draft for both. This machine used 4 KiB pages, 14 AVX-512 VNNI workers, a 15-CPU quota, a 100 GiB memory limit, MUSA 5.2 and mp_22. The device has 48 GiB of VRAM.

1. Build the reference using the entire adaptive build sequence. Save its `src` and `BUILD_DIR` paths. Leave that build intact.
2. In a fresh tree, repeat the sequence **through** `bash experiments/adaptive/apply.sh "$src"`. Continue below in the experiment repository root. Set `src` and `BUILD_DIR` for this second tree. The script checks the input sources before applying the CPU and model changes.

```bash
set -euo pipefail
umask 077
export MUSA_HOME=/usr/local/musa
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
export FIRST_USE_VARIANT=balanced
bash experiments/first-use/apply.sh "$src"
cmake --build "$BUILD_DIR" --target llama-server -j 8
RESIDENCY_BUILD=first-use bash experiments/residency/build-device.sh "$PWD/tensor/libs4firstuse.so"
```

Use a new output path for each device build. The wrapper expects the chosen binary at `tensor/libs4firstuse.so` in that copy of the experiment repository. Keep the CPU library, model loader and device library together. Loading one without the others can fail. The [prior generator](prior.py) reconstructs a C++ table from an aggregate histogram and the original development receipts. It checks the SHA-256, the nine contributing task IDs and their 332 verification passes. The tables for earlier development screens were smaller.

For a small numerical check on the same CPU, set `ADAPTIVE_SRC` to the first source tree and `SHARD_INPUT` to the absolute path of the second target GGUF shard. The file is read only. The synthetic dot test covers both matrix shapes, one through six active positions and two alignments. The file test forces misses, checks exact bytes across reuse and eviction and forces a failed read to verify the fallback.

```bash
taskset -c 32-45 bash experiments/first-use/check-host.sh "$ADAPTIVE_SRC" "$src"
```

## Start an isolated server

Set absolute `MODEL` and `DRAFT` paths. Keep all six shards in the same directory with their original names. Use the [long fixture preparation](../continuation/README.md#3-measure-one-long-continuation) to create a compatible local cache snapshot and the two archived request bodies. Keep the private fixture outside this repository. Restoring it replaces test slot zero. Never aim this test at an active user's session.

```bash
export MODEL DRAFT BUILD_DIR
export CPU_LIST=32-63 PORT=18082 CACHE_MIB=2048
export SLOT_DIR="$PWD/private-slots"
: "${CASE:?Absolute path of long.private.jsonl}"
: "${SNAP:?Absolute path of the original 132270-token snapshot}"
test -r "$CASE" && test -r "$SNAP"
test "$(realpath "$(dirname "$SNAP")")" = "$(realpath "$SLOT_DIR")"
LAB="$(mktemp -d)"
bash experiments/first-use/serve.sh >"$LAB/server.log" 2>&1 &
PID=$!
echo "$PID $LAB"
```

Wait for `/health` on the loopback port. Check startup for `E20 startup experts=2730`, 3,450 total slots and 720 remaining expert positions. The service context is 1,048,576 tokens. A configured context limit does not measure performance at that length. Keep a dedicated process with immutable mappings. No hot swap, remapping, adapter change or parallel server slot has been validated.

## Replay one period

Run the commands below in the same shell as the test server. Set `PERIOD` to the corresponding entry in the locked plan. Use the original adaptive wrapper with its matching libraries in the two reference periods. Change the build directory when changing profiles. Stop the previous test process before starting the next. The four periods ran in the order shown.

| Period | Process label | Server | Six fresh cases, each followed by L |
|---|---|---|---|
| a-control | goalac | Adaptive | h01, h05, h09, h02, h06, h10 |
| a-candidate | goalat | Balanced | h01, h05, h09, h02, h06, h10 |
| b-candidate | goalbt | Balanced | h03, h07, h11, h04, h08, h12 |
| b-control | goalbc | Adaptive | h03, h07, h11, h04, h08, h12 |

```bash
PERIOD=a-candidate
case "$PERIOD" in
  a-control)   TAG=goalac ;;
  a-candidate) TAG=goalat ;;
  b-candidate) TAG=goalbt ;;
  b-control)   TAG=goalbc ;;
  *) exit 2 ;;
esac
case "$PERIOD" in
  a-*) SEQ=h01,L,h05,L,h09,L,h02,L,h06,L,h10,L ;;
  b-*) SEQ=h03,L,h07,L,h11,L,h04,L,h08,L,h12,L ;;
esac
run_period_phase() {
  python3 scripts/first_trials.py --port "$PORT" --pid "$PID" \
    --cases "$CASE" --slot "$SNAP" --allow-ram-cache --mode "$TAG" \
    --epoch "$1" --schedule "$2" --timeout 350 \
    --out "$LAB/$3.jsonl" --faults "$LAB/$3.faults.csv"
}
run_period_phase 1 L,L,L learn
run_period_phase 10 "$SEQ" exposure
kill -TERM "$PID"
wait "$PID"
```

Each L restores the snapshot and sends both archived continuations, one at a time. Each coding ID sends one new greedy request, seed 42, up to 128 output tokens, with prompt reuse disabled and natural termination allowed. The client checks usage, text events and actual cache reuse. It reads the server process counters before the POST, at the first text and after the body. Initial service setup and explicit snapshot restore time are outside first-text latency and are recorded separately.

For a local paired comparison, point `analysis/first_use.py` to the two associated `exposure.jsonl` files. The published four-period report requires its own locked receipt hierarchy. Do not overwrite the archived files to examine another trial.

## Optional diagnostics

[Instrumentation and kernel checks](diagnostic/README.md) describes the measured memory variants, timing windows, failure cases and the counters to retain. Diagnostic builds can add work after the last text. Use the default balanced process for service timing.
