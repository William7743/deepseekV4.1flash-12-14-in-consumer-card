# One-slot replay after a long conversation

[Results](../../docs/lookahead.md) · [Frozen plan](../../measurements/lookahead/lock27.json) · [Measurements](../../measurements/lookahead/README.md)

## Check the existing measurements

Run these from the project root with Python 3.10 or newer. Only the chart needs Matplotlib.

```bash
python3 analysis/lookahead_report.py
python3 analysis/lookahead_micro.py
python3 analysis/schedule_pairs.py --require-drafts \
    measurements/lookahead/a27base/exposure.jsonl measurements/lookahead/a27trial/exposure.jsonl
python3 analysis/lookahead_figure.py docs/lookahead.png
```

The report requires the original question set, schedule, response hashes, token counts, cache counts, number of proposals and number accepted. It checks that both streams contain one nonempty content event for each generated token. This last property is specific to these probes. Clients using other models should first confirm it themselves.

## Build the two servers

Use separate repository copies, source directories and build directories. The model is the six-shard 1214 Q2_K_S target with its matching DSpark draft. Keep the original shard names. The design assumes a single immutable model, one slot and one active graph. Our Linux host had 4 KiB pages, a 100 GiB memory limit, a 15-core quota, Xeon Gold 6430 cores with AVX-512 VNNI, VBMI, DQ and AMX INT8, and one 48 GiB S4000 using MUSA 5.2. The kernel sources target mp_22.

1. Build the [previous balanced profile](../first-use/README.md#build-two-installations) unchanged for the control.
2. Repeat in a fresh llama.cpp tree at `1f073164f92910765f9d4bbb1813af7b911f0d12`. Stop after applying `experiments/first-use/apply.sh`. Keep the same CMake configuration. The next three checked patches are cumulative.
3. Run the following in the candidate copy. Set absolute paths for `src`, `BUILD_DIR` and a private `LAB` directory outside the checkout. The check directory and output library must be new. The device checks require an available S4000.

```bash
set -euo pipefail
umask 077
export MUSA_HOME=/usr/local/musa
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
export BUILD_DIR
bash experiments/agent/prefill/apply.sh "$src"
bash experiments/agent/panels/apply.sh "$src"
bash experiments/lookahead/apply.sh "$src"
cmake -S "$src" -B "$BUILD_DIR" -DCMAKE_C_FLAGS="-mamx-tile -mamx-int8"
cmake --build "$BUILD_DIR" --target llama-server -j 8
RESIDENCY_BUILD=first-use FIRST_USE_VARIANT=balanced \
  S4_BUILD_AGENT_PREFILL=1 S4_BUILD_AGENT_PANELS=1 S4_BUILD_LOOKAHEAD=1 \
  S4_CHECK_LOOKAHEAD="$LAB/checks" bash experiments/residency/build-device.sh \
  "$PWD/tensor/libs4agent-prefill.so"
```

The checks exercise the MXFP4 draft path, dense Q8 tail and linked attention output projections. Use the same paths for each paired binary. Never combine CPU and GPU components from the two builds. The SHA checks in [apply.sh](apply.sh) verify source files before and after patching.

## Make the inputs

Use [the continuation procedure](../continuation/README.md#3-measure-one-long-continuation) to prepare a private compatible snapshot of 132,270 tokens. Set `SNAP` to its absolute path inside the disposable server's slot directory. Use the [pinned corpus](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/tree/23f152f6f0f9399a85901b89a6458def0ef16729) as `WEKA_ZST` and the matching local tokenizer directory as `TOKENIZER`. The scripts check the uncompressed corpus SHA-256. Reuse an existing long archive if already generated. The following commands write new files.

```bash
# Run in the AIPerf 0.15.0 Python environment
python3 scripts/agentx_long_inputs.py --trace "$WEKA_ZST" --tokenizer "$TOKENIZER" --out "$LAB/cases"
CASE="$LAB/cases/long.private.jsonl"
python3 scripts/append_inputs.py "$WEKA_ZST" "$CASE" "$TOKENIZER" "$LAB/append.private.json"
```

The long pair consists of two archived requests. For the sensitivity probes the script takes a synthetic suffix from another public trace pair, re-encodes it and attaches it to the fixed synthetic prefix. It produces six variants. The locked comparison uses 256 and 1,536 new tokens with exactly 132,159 tokens reused. The server usage check aborts if the template or tokenization disagrees. The six independent [coding questions](../../scripts/transfer_cases.py) need no external file.

## Run four fresh processes

Start just one server at a time. The client replaces slot zero. Use a dedicated loopback endpoint with no other callers. The tested process used physical cores 32–63 on the second NUMA node. Review that selection on another machine.

```bash
export MODEL DRAFT BUILD_DIR
export CPU_LIST=32-63 PORT=18082 CACHE_MIB=2048 SLOT_DIR="$(dirname "$SNAP")"
# In the control copy
FIRST_USE_VARIANT=balanced bash experiments/first-use/serve.sh
# In a separate candidate period, use the candidate copy instead
bash experiments/lookahead/serve.sh
```

Use the server PID for each period. For diagnostic checks only, set `LOOKAHEAD_MODE=verify-draft` on the candidate. That reruns draft dots with the reference and stops on any output mismatch. Keep it off when timing.

| Period | Build | First encounters |
|---|---|---|
| a27base | Balanced | n01, n03, n05 |
| a27trial | Candidate | n01, n03, n05 |
| b27trial | Candidate | n02, n04, n06 |
| b27base | Balanced | n02, n04, n06 |

Run once per period from a second shell. Set `PERIOD`, `PID`, `SNAP`, `CASE` and `LAB`. Stop the test server before starting the next period. Do not change the host page cache.

```bash
set -euo pipefail
umask 077
case "$PERIOD" in
  a27base|a27trial) order=n01,L,n03,L,n05,L ;;
  b27trial|b27base) order=n02,L,n04,L,n06,L ;;
  *) exit 2 ;;
esac
mkdir "$LAB/$PERIOD"
measure_phase() {
  python3 scripts/first_trials.py --pid "$PID" --port 18082 \
    --cases "$CASE" --slot "$SNAP" --allow-ram-cache \
    --append-file "$LAB/append.private.json" --mode "$PERIOD" --timeout 450 \
    --epoch "$1" --schedule "$2" --out "$LAB/$PERIOD/$3.jsonl" \
    --faults "$LAB/$PERIOD/$3.faults.csv"
}
measure_phase 1 L,L,L learn
measure_phase 10 "$order" exposure
measure_phase 35 A256,A1536 append
```

Use `analysis/schedule_pairs.py --require-drafts` on corresponding phases from two periods. Only use the archived lock for the original experiment. Record fresh checksums for your own executables, launcher and client. Machine-specific launch scripts and private snapshots are excluded from this repository.
