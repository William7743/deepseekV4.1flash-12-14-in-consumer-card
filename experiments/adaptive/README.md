# A single S4000 serving two workloads

This is a research build for **one local client, one slot, one fixed model and one draft per process**. The [experiment report](../../docs/adaptive.md) separates the first encounter, profile construction, repeated switches, and a change in the coding task. The service switches its own policy at request boundaries. The client supplies ordinary streaming chat requests.

## Recompute without running the model

Use Python 3.10+ in the repository root. The report checks the complete archive before applying a display filter.

```bash
python3 analysis/adaptive_report.py
python3 analysis/adaptive_report.py --pair reserve-code reserve-long
python3 analysis/adaptive_report.py --timeline reserve-code
python3 analysis/adaptive_report.py --timeline light-code
python3 analysis/adaptive_report.py --all --json > /tmp/s4000-report.json
python3 analysis/switch_windows.py measurements/adaptive/mapped-code/cross.jsonl --before L
python3 -m unittest discover -s analysis
python3 -m unittest discover -s scripts
```

## Build in a separate installation

Start with the hardware, compiler and GGUF [prerequisites](../../docs/reproduce.md). Use a fresh checkout of this experiment repository. The tensor build writes supporting libraries inside it. The test system ran Linux 5.15, 4 KiB pages, 14 CPU workers with AVX-512 VNNI and MUSA 5.2 targeting mp_22. See [the pinned source and build order](../continuation/README.md#1-build-once). Stop at the end of the continuation CPU and model patches. Include the agent branch patch. Keep the original common draft source until the adaptive patch is applied. The following is the complete sequence.

```bash
set -euo pipefail
umask 077
export MUSA_HOME=/usr/local/musa
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
src="$PWD/vendor/adaptive-llama"
export BUILD_DIR="$PWD/build-adaptive"
git clone https://github.com/ggml-org/llama.cpp.git "$src"
git -C "$src" checkout --detach 1f073164f92910765f9d4bbb1813af7b911f0d12
bash tensor/build.sh "$src" "$BUILD_DIR"
for patch in experiments/decode/decode.patch experiments/agent/agent.patch experiments/agent/branch.patch; do
    git -C "$src" apply --check "$PWD/$patch"
    git -C "$src" apply "$PWD/$patch"
done
bash experiments/continuation/apply.sh "$src"
bash experiments/adaptive/apply.sh "$src"
cmake --build "$BUILD_DIR" --target llama-server -j 8
RESIDENCY_BUILD=adaptive bash experiments/residency/build-device.sh "$PWD/tensor/libs4adaptive.so"
bash experiments/adaptive/check.sh "$src"
```

The [fingerprints](fingerprints.txt) list each changed source path and its SHA-256 before and after the adaptive patch. The six-shard 1214 Q2_K_S model and matching DSpark GGUF stay outside Git. Use absolute paths in `MODEL` and `DRAFT`. Keep the process dedicated to these immutable files. Restart to change models. Do not hot-swap adapters, replace weight mappings, sleep and remap the model, or add parallel slots to this experimental cache. The row identifiers are valid for the lifetime of one mapping. Ordinary restart resets the learned state.

## Measure the two orders

Use an idle card. Give this process its own private slot directory. The [132K preparation instructions](../continuation/README.md#3-measure-one-long-continuation) explain how to get the archived request bodies and a compatible snapshot. Use only a snapshot generated locally from the identical target, draft, context and checkpoint policy. A restore replaces the contents of test slot zero. Never point the test at an in-use service.

```bash
export MODEL DRAFT
export CPU_LIST=32-63 PORT=18082
export SLOT_DIR="$PWD/private-slots"
export CACHE_MIB=0 S4_SWITCH_TRACE=1
: "${CASE:?Absolute path to long.private.jsonl}"
: "${SNAP:?Absolute path to the compatible 132270-token snapshot in SLOT_DIR}"
test -r "$CASE" && test -r "$SNAP"
test "$(realpath "$(dirname "$SNAP")")" = "$(realpath "$SLOT_DIR")"
LAB="$(mktemp -d)"
bash experiments/adaptive/serve.sh >"$LAB/server.log" 2>&1 &
PID=$!
echo "$LAB $PID"
```

Wait until `curl -fsS "http://127.0.0.1:$PORT/health"` returns a healthy status. Use the same shell. Each `L` restores the same snapshot once and sends both long continuations sequentially. Each `C` sends a new uncached 55-token Python question, then consumes 128 output tokens. Only the server observes expert selections. The client epoch is an output label.

```bash
extra=()
measure() {
    local phase=$1 schedule=$2 epoch=$3
    python3 scripts/switch_trials.py --pid "$PID" --port "$PORT" \
        --cases "$CASE" --slot "$SNAP" --epoch "$epoch" --schedule "$schedule" \
        --out "$LAB/$phase.jsonl" --faults "$LAB/$phase.faults.csv" "${extra[@]}"
}
measure begin C,C,C 1
measure learn L,L,L 10
measure cross C,L,C,L,C,L,C,L,C,L,C,L 20
python3 analysis/switch_windows.py "$LAB/cross.jsonl" --before L
```

For the reverse order, start a fresh process, with a new private result directory, using the same model, settings and initial snapshot. Stop only the isolated test server, after all its requests have finished. Use the new PID and directory in the shell above.

```bash
measure warm L,L,L 1
measure work C,C,C,C 10
measure swap L,C,L,C,L,C,L,C,L,C,L,C 20
python3 analysis/switch_windows.py "$LAB/swap.jsonl" --before C
```

For the service-style 2 GiB RAM cache, start a separate process with `CACHE_MIB=2048` and pass `--allow-ram-cache` to the client. The report separates 132,159 and 132,223 reused tokens for each branch. The second condition has only four new input tokens. Keep the first, slow requests in their own files. Neither the HTTP decode rate nor response TTFT includes the explicit slot restore. The report also includes restore-to-first-text and restore-to-final-body timings.

```bash
extra=(--allow-ram-cache)
measure begin C,C,C 1
measure learn L,L,L 10
measure cross C,L,C,L,C,L,C,L,C,L,C,L 20
measure types X,L,X,L,X,L,X 40
python3 analysis/switch_windows.py "$LAB/types.jsonl" --before L
```

## Change the coding task

For the controlled `CACHE_MIB=0` run, continue immediately after `cross` ends with `L`. Use that original process and its result directory.

```bash
extra=()
measure lru P,P,P,L,P,L,P,L,P 40
python3 analysis/switch_windows.py "$LAB/lru.jsonl" --before L
measure sql L,S,L,S,L,S,L,S 60
python3 analysis/switch_windows.py "$LAB/sql.jsonl" --before P
```

`P` is Python LRU, `S` is PostgreSQL and `X` is TypeScript binary search. These are the [existing transfer prompts](../../scripts/draft_transfer.py). They have separate four-proposal [reference digests and acceptance counts](../../measurements/decode/proposals/transfer.jsonl). The first exposure to a new prompt is a different test from returning to a learned one. The report preserves both. The client enforces the input and event counts. The offline verifier checks the digests as well.

## Inspect a costly switch

For a separate diagnostic run, take the two page snapshots in the gap between completed requests. The optional comparison needs NumPy and the pinned llama.cpp `gguf-py` package. The scans add idle time and may perturb memory. Keep the baseline timing run independent.

```bash
export PYTHONPATH="$src/gguf-py:${PYTHONPATH:-}"
files=(--model-directory "$(dirname "$MODEL")" --draft "$DRAFT")
python3 scripts/weight_pages.py "${files[@]}" --out "$LAB/before"
measure isolated C 80
python3 scripts/weight_pages.py "${files[@]}" --out "$LAB/after"
python3 scripts/weight_pages.py "${files[@]}" --compare "$LAB/before" "$LAB/after" --out "$LAB/map"
```

Compare the aggregate changes with the server process read counter. Page maps show what was resident at two instants. They cannot capture every intermediate read or eviction. Tensor ranges may overlap at boundary pages. Keep snapshots, page maps, request bodies and raw server logs private. The published evidence contains only timings, anonymous counters, workload labels and digests.

## Check temporary host memory

The selected configuration leaves the temporary target lock disabled. The draft-only setting is separate. The optional comparison is preserved at the [reservation revision](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/tree/023b0ce65c0e496228092d24090fff5c37081de3/experiments/adaptive).

The experimental long-profile reservation needs a cgroup v2 host, a reported cap of at least 96 GiB, at most 12 GiB of anonymous memory at the check, and a sufficient process memlock allowance. There is no limit change in the launcher. Use a separate test process. A draft lock and a temporary target lock are distinct. The server reports the range size and any lock or release failures in its log.

To measure the latter, start this sampler in another shell after the first prompt. It runs in the same cgroup as the server. Give it the server PID and the test directory from the first shell.

```bash
python3 scripts/hold_samples.py --pid "$PID" --out "$LAB/activity.csv" --stop-file "$LAB/done"
```

After the last reply, run `touch "$LAB/done"` while the model is idle. Check the starting and final locked range in the CSV and the matched hold and release events in the server log. The sampled peak may miss short transitions. The locked address range is a limit on protected pages, distinct from measured resident bytes.

## Runtime checks

Keep the exact `1214-Q2_K_S-00001-of-00006.gguf` suffix. The server resolves the current process's read-only last-shard mapping using the sibling filename. It records a page-presence bitmap once at the first successful plan. If the mapping is missing or the page size differs, this optimization is unavailable. The server never writes to the file.

Look for `S19 draft pin`, `S19 dense resident`, `S19 footprint` and `S19 rebalance` in the local log. During a substantial change, `S19 budget` records the numbers of missing expert and last-shard pages and a target for spare memory, in 4 KiB pages. `S19 settle` reports work done before completing the response. Check the client’s full HTTP duration as well as the last text event. An eviction hint is advisory. A request can still fault if the operating system reclaims pages again.
