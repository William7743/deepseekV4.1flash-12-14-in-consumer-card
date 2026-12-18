# Reproduce the verification and CPU experiments

[Results](../../docs/pass-cost.md) · [Hardware receipts](../../measurements/pass-cost/README.md) · [Frozen run order](../../measurements/pass-cost/frozen65.json)

This is an **experimental** patch for a single active sequence on the pinned DeepSeek V4.1 implementation. The S4000 test failed its long-session criterion. Keep the installed control intact. Use a fresh build and a disposable slot. The small CPU models below have random weights, a deliberately small output alphabet and no useful language capability.

## Inspect existing measurements

From the repository root, Python 3.10 or newer is sufficient for the numerical audits.

```bash
python3 analysis/pass_cost.py
python3 analysis/pass_cost_checks.py
python3 analysis/pass_cost_cpu.py
python3 analysis/burst_audit.py
python3 -m unittest discover -s analysis -p 'test_pass_cost.py'
```

## Source and architecture

Set `LAB` to an existing private working directory outside this repository. Pin [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/1f073164f92910765f9d4bbb1813af7b911f0d12). The installer accepts LF files only. Its checks cover [the graph and cache](layout.txt), [server and checkpoint logic](server.txt) and, for the full host, [CPU dispatch](q2.txt). Recompile the whole host from source since the cache class layout changes. Never mix the modified headers with unmodified objects that allocate that class.

```bash
set -euo pipefail
umask 077
export LAB
git -c core.autocrlf=false clone --filter=blob:none --no-checkout \
  https://github.com/ggml-org/llama.cpp.git "$LAB/llama-cpu"
git -C "$LAB/llama-cpu" -c core.autocrlf=false checkout --detach \
  1f073164f92910765f9d4bbb1813af7b911f0d12
export SRC="$LAB/llama-cpu"
export BUILD="$LAB/build-cpu"
python3 experiments/pass-cost/apply.py "$SRC" --profile cpu
```

The CPU profile includes the previous four-snapshot reference switch, the new [server behavior](server.patch) and [prefill layout](layout.patch). All new behavior is opt-in. The deployed-stack patch has different context because that source already includes the earlier single-slot hooks.

| Switch | Behavior |
|---|---|
| `S4_MIXED_WORKLOAD=1 E49_ROLLBACK=4` | Previous experiment’s override. Four physical target snapshots even with a five-position draft limit. |
| `S4_LAYOUT_FOUR=1` | On single-sequence DeepSeek V4.1 with five physical snapshots, standard SWA of at least 32 positions and a physical batch limit above six, retain the four-position layout for row selection, masking and batch partitioning. |
| `S4_SUFFIX_TRIM=1` | Optional depth-four experiment. Try partial removal only for contiguous, single-slot, greedy DSpark text with a usable native suffix. The regular checkpoint remains available for full rejection. |
| `S4_LAZY_SAMPLER=1` | Omit sampler snapshots for short requests only when the target cannot enter the replay branch. |
| `S4_CORRECTION_ONLY=1` | After rejection of a five-position draft, process its verified correction once without drafting. Applicable after a successful partial trim or at physical depth five. |
| `S4_SUFFIX_AUDIT=1` | Emit numeric verification and generation counters, including single-token steps. |
| `S4_PAIR_ROWS=1` | On the full S4000 branch, pair rows in the short-request Q2_K CPU path. `S4_PAIR_ROWS_CHECK=1` also recomputes every eligible tile with the old kernel. |

## Local model tests

The development build used MinGW GCC 16.2, Ninja and a 64-bit Windows x86 host. The following uses Bash syntax. Configure and build a static CPU library and loopback server. A full checkout includes the upstream UI provisioning scripts even when UI assets and network downloads are disabled.

```bash
cmake -G Ninja -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  '-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG' '-DCMAKE_C_FLAGS_RELEASE=-O2 -DNDEBUG' \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=ON -DGGML_CCACHE=OFF \
  -DGGML_OPENMP=OFF -DGGML_CPU_REPACK=OFF -DLLAMA_BUILD_COMMON=ON \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_SUBPROCESS=OFF
cmake --build "$BUILD" --target llama-server -j 2
export PYTHONPATH="$SRC/gguf-py"
```

Install the Python dependencies of the pinned `gguf-py` in a separate environment. The fixture generator uses that checkout and NumPy. Under MinGW the executable suffix is `.exe`. The following links the static archives from the measured Windows build. On Linux replace the GGML archive names with the corresponding `libggml*.a` files from your build and use `-pthread -ldl` in place of the Windows system libraries and stack option.

```bash
for name in check-state check-layout; do
  g++ -O2 -std=c++17 -fno-fast-math -I"$SRC/include" -I"$SRC/ggml/include" \
    "experiments/pass-cost/$name.cpp" -Wl,--stack,33554432 -Wl,--start-group \
    "$BUILD/src/libllama.a" "$BUILD/ggml/src/ggml.a" \
    "$BUILD/ggml/src/ggml-cpu.a" "$BUILD/ggml/src/ggml-base.a" \
    -Wl,--end-group -lws2_32 -lbcrypt -lpsapi -o "$LAB/$name.exe"
done
python3 experiments/pass-cost/check-grid.py "$LAB/check-state.exe" \
  "$LAB/check-layout.exe" "$LAB/state-results"
python3 experiments/pass-cost/check-streams.py "$BUILD/bin/llama-server.exe" \
  "$LAB/state-results/streams.csv"
```

The grid tests compare continuations with a clean prefix and an altered rejected suffix. The five-layer fixture has a KV-sharing layer after the last KV source so that prompt pruning is exercised. A separate check compares the old checkpoint flow, which evaluates tokens in differently shaped batches. Small rounding differences are reported independently from changed greedy choices. The stream driver runs temporary servers on clean loopback ports with generated credentials and compares generated token IDs and text. It launches an independent process per seed, alphabet and policy. It does not use any commercial endpoint or the public model weights.

## AVX-512 CPU checks

These require GCC on x86-64 with AVX-512F, DQ, BW, VNNI and F16C. The control builder reconstructs the exact Q2 implementation from this project's earlier patches and extracts the dense Q8 calculation. The CPU checks need no model or GPU.

```bash
python3 experiments/pass-cost/controls.py "$LAB/cpu-headers"
for binary in check-q2 bench bench-team; do
  flags=()
  if [[ "$binary" == bench-team ]]; then flags=(-fopenmp); fi
  gcc -std=c11 -O3 -march=native -fno-fast-math -Wall -Wextra "${flags[@]}" \
    -I"$LAB/cpu-headers" "experiments/pass-cost/$binary.c" -lm -o "$LAB/$binary"
done
"$LAB/check-q2"
"$LAB/bench" 14 96 0 14253789 >"$LAB/single.csv"
"$LAB/bench-team" 4 12 2 81744601 >"$LAB/team-a.csv"
"$LAB/bench-team" 4 14 4 7103769 >"$LAB/team-b.csv"
```

The single-worker sweep tests one reused tile and a rotating buffer of at least 32 MiB. The team sweep uses 16 complete 3,870,720-byte projections and 32 dynamically scheduled work items per projection, with offsets 0 and 32. Each paired measurement reverses which version runs first. The control and candidate operate on the same input bytes. Wall time covers the computation, including activation setup inside the kernels. Initialization, data generation and comparisons are outside the clocks. The Q8 candidate stays in the isolated tests.

## Paired S4000 run

Use separate checkouts, separate build directories and the same GGUF, DSpark, snapshot and benchmark client. The control is the previously installed [switch-intervals profile](../switch-intervals/README.md). The candidate extends the [asynchronous expert build](../async-experts/README.md), including the optional confidence patch. Prepare that stack through the host `confidence` step, before recompilation. The MUSA projection library follows the routed-flow instructions and is unchanged in this iteration.

**Source discrepancy.** The binary used in the timed run came from an older internal continuation graph. It looked for `S4_I17_CANDIDATES` in the candidate-block scorer. The public continuation patch and launcher use `S4_CONTINUATION`. One expression differs in [the two checked input variants](layout.txt). It controls the optional fast path for eligible long attention. The default installer keeps the public selector. The reported S4000 measurements apply to the explicitly archived variant. Do not attribute the full long-context slowdown to rollback depth.

```bash
# On the prepared async + confidence tree, choose ONE variant.
python3 experiments/pass-cost/apply.py "$SRC" --profile s4000
# Exact archived graph instead, on a separate identically prepared tree
# python3 experiments/pass-cost/apply.py "$SRC" --profile s4000-as-tested

cmake --build "$BUILD_DIR" --target llama-server -j 4
# Set up the matching MUSA build, MODEL, DRAFT, BUILD_DIR and SLOT_DIR as in routed-flow.
export PORT=18082 CPU_LIST=32-63
export ROUTED_FLOW_MODE=pass-cost PASS_COST_MODE=adaptive
# For the archived graph only, explicitly reproduce the older selector.
# export PASS_SCORE_SELECTOR=as-tested
bash experiments/routed-flow/serve.sh
```

Use `PASS_COST_MODE=check` for duplicate arithmetic checks, `five` for fixed five with the one-token follow-up, or `nofollow` for fixed five without that follow-up. The latter two are diagnostic. `PASS_SCORE_SELECTOR=alias` supplies the missing flag to a binary with the old name for an isolated comparison. Use identical relative paths to the dependent libraries and preserve the same environment between arms. Never run the duplicate-work mode for performance.

Prepare the [same 132,270-token session and synthetic tool returns](../lookahead/README.md#make-the-inputs). The measured plan starts a fresh process per label. For each, set `PID` to the current disposable server, `SNAP` to its saved session, `CASE` to the matching request archive and `PERIOD` to the label. A restore replaces slot zero. After each period stop the disposable process before starting another. The run order in the [manifest](../../measurements/pass-cost/frozen65.json) is fixed.

```text
p1xbase  p1xnew  p2xnew  p2xbase  p3xnew  p3xbase  p4xbase  p4xnew
```

```bash
[[ "$PERIOD" =~ ^p([1-4])x(base|new)$ ]] || exit 2
question=p0${BASH_REMATCH[1]}
dest="$LAB/$PERIOD"
mkdir "$dest"
record_phase() {
  local options=()
  if [[ "$3" != append ]]; then options=(--quota "$dest/$3.quota.csv"); fi
  python3 scripts/first_trials.py --pid "$PID" --port 18082 --allow-ram-cache \
    --slot "$SNAP" --cases "$CASE" --append-file "$LAB/append.private.json" \
    --mode "$PERIOD" --timeout 450 --epoch "$1" --schedule "$2" \
    --out "$dest/$3.jsonl" --faults "$dest/$3.faults.csv" "${options[@]}"
}
record_phase 1 L,L learn
record_phase 10 "$question,L" exposure
if [[ "$PERIOD" = p4xbase || "$PERIOD" = p4xnew ]]; then
  record_phase 35 A256,A1536 append
fi
```

Keep raw server logs and traces private. The archived analyses use a numeric sidecar with the `S19 dispatch`, `PC61`, `PC64` and `PC65` lines. Recheck answer hashes, event counts, token counts and cache usage after each comparison. The published prompts were held out before this run. A future first-exposure test needs new questions and a fresh manifest.
