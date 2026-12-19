# Controlling DSpark verification work

[Results](../../docs/spec-policy.md) · [Run records](../../measurements/spec-policy/README.md) · [Audit](../../analysis/spec_policy.py)

This is an opt-in experiment on the single-slot [S4000 compute stack](../compute/README.md) with a five-position, anchor-first DSpark draft, native rollback depth five and the original four-position prefill layout. The target still checks every proposal. No token is accepted by confidence alone.

## How the policies decide

The preceding [confidence gate](../async-experts/confidence.patch) first decides whether it will even generate the fifth proposal, using cumulative acceptance and complete-block frequency. If it generates five, it can still cut the block to four when the product of the five confidence scores is below 0.78. A partial rejection of a full block may trigger one correction-only pass on the prior profile.

- [Prefix selection](policy73.h) offers a fresh five-token block at every eligible opportunity, bounded by the remaining output and context. Each position gets a cumulative confidence equal to the product up to that position. The controller blends it with earlier observed prefix successes, using weight eight for the current prediction and a 0.84 decay on past observations. A width of four cannot tell us whether a fifth token would have matched.
- For widths three, four and five, score **one target token plus expected accepted proposals**, divided by relative pass duration. The initial relative prices are 0.91, 1.00 and 1.10. A per-width prior equivalent to six samples at 155 ms times the corresponding ratio stabilizes early decisions. The measured samples are clipped to 80–245 ms. Relative prices for three and five stay inside 0.87–0.98 and 1.04–1.16. These are engineering heuristics. They carry no accuracy guarantee.
- Pick the prefix with the largest score. When the first four positions are certain and no history exists, the fifth needs a greater than 50% estimated chance of acceptance to justify a 10% premium. This example is tested directly. Missing or invalid scores fall back to at most four. For the final one to three positions, the remaining budget sets the maximum.
- The cost and full-width variants keep the correction token and immediately allow a new draft. This disables the optional one-token follow-up. The normal target acceptance, first disagreement, end-of-generation handling, context rollback and draft feature injection still run.
- [The greedy rank shortcut](verify73.h) checks whether the configured chain preserves the unique maximum. It uses [an exact two-scan maximum](peak73.h) for supported raw logits. Ties, nonfinite input, a banned highest token, nonzero penalties, grammar or reasoning constraints, probability output, active sampling and preselected backend scores all fall back to the reference path. The usual sampler acceptance callback updates token history. Do not enable on a general-purpose sampling service.

The [request state](schedule73.h) resets for each new user request. The experimental path is limited to greedy DSpark under the earlier mixed-workload dispatcher. Long prompts starting at 4,096 tokens retain the two-proposal policy. Timing feedback means the cost policy can make different width decisions across repeated runs. The counters record what actually happened.

## Build

Use the [previous build recipe](../compute/README.md#build) up to and including the compute CPU installer, before compiling. Use a fresh private checkout pinned to [llama.cpp 1f07316](https://github.com/ggml-org/llama.cpp/tree/1f073164f92910765f9d4bbb1813af7b911f0d12) and the previous MUSA library. No GPU weight or kernel changes are needed. The measured test used the same existing target and draft checkpoint files. Only the common library was relinked for this comparison.

```bash
python3 experiments/spec-policy/install.py "$SRC/common"
# On the tested AVX2-capable Linux CPU, use the same compile flags for these two translation units.
printf '\nset_source_files_properties(sampling.cpp speculative.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")\n' >> "$SRC/common/CMakeLists.txt"
cmake --build "$BUILD_DIR" --target llama-server -j 4
```

The two edited source files and four headers have [recorded digests](../../measurements/spec-policy/guard73.json). The portable implementation uses a scalar maximum when compiled without AVX2. Keep all binaries fixed between the old and candidate policies.

### Standalone checks

From this repository root, choose an empty private directory `LAB`.

```bash
g++ -std=c++17 -O3 -mavx2 -Wall -Wextra -Werror \
  experiments/spec-policy/check_policy.cpp -o "$LAB/check-policy"
"$LAB/check-policy"
```

The test compares the maximum search to an independent scalar oracle. It exercises invalid confidence scores, tail budgets, history decay, threshold boundaries and all 62 nonempty match masks up to five positions. The masks test prefix bookkeeping. The real server and synthetic streams exercise the acceptance loop. The checks provide experimental evidence only.

For the optional Windows CPU check, start in a **separate** fresh LF checkout with the [pass-cost CPU overlay](../pass-cost/README.md#local-model-tests). Apply the two relevant speculative source changes only, then the fixture version which replaces the MUSA notification with a local request reset. Compile the CPU server with the original CPU profile settings and run the fixture. Supply `gguf-py` from the pinned source and NumPy.

```bash
git -C "$SRC" -c core.autocrlf=false apply --include=common/speculative.cpp "$PWD/experiments/adaptive/runtime.patch"
git -C "$SRC" -c core.autocrlf=false apply --include=common/speculative.cpp "$PWD/experiments/async-experts/confidence.patch"
python3 experiments/spec-policy/install.py "$SRC/common" --fixture
# Compile the CPU-only server per the linked profile above.
python3 experiments/spec-policy/check_streams.py "$BUILD_DIR/bin/llama-server.exe" "$SRC" "$LAB/fixtures.csv"
```

The fixture uses a 5,120-token window and small random weights. It includes both high-rejection data and a return from a 4,110-token prompt. Do not use it to estimate production throughput. An initial Windows build with aggressive flags on the replacement translation units exited during startup. The recorded run uses the original CPU build optimization level. The Linux server has its own reference verification and native AVX2 checks.

## Run on a disposable endpoint

Keep the [compute launch environment](../compute/README.md#run-the-comparison) and use one fresh process for each period. The reference profile called `base` in the manifest uses the earlier installed switch-intervals build in a separate directory. The remaining labels use the same experiment library and branches.

| `SPEC_PROFILE` | Policy |
|---|---|
| `old` | Prior cumulative width decision, original sampler, correction-only enabled |
| `rank` | Prior width decision and follow-up with faster greedy rank selection. Available as a fallback. |
| `cost` | Cost-based verification prefix, faster rank selection, immediate redrafting |
| `max` | Up to five proposals bounded by the remaining budget, faster rank selection, immediate redrafting |
| `verify` | Cost profile with a reference check for each accelerated decision. Exclude its speed from comparisons. |

```bash
PORT=18082 SPEC_PROFILE=cost bash experiments/spec-policy/serve.sh
```

Use a dedicated test process. The restore operation replaces slot zero. Set `PID`, `CASE`, `SNAP`, `LAB` and `PERIOD` as in the compute guide. Keep the compressed session, conversation input and unfiltered server logs private. Follow the [frozen order](../../measurements/spec-policy/frozen73.json) and [profile choice](../../measurements/spec-policy/selection73.json).

```bash
case "$PERIOD" in
  verify73a|ref73a|cost73a|max73a) warm=L; seq=k03,L,k02,L ;;
  j[1-3]xbase|j[1-3]xold|j[1-3]xnew) warm=L,L; seq="j0${PERIOD:1:1},L" ;;
  *) exit 2 ;;
esac
dest="$LAB/$PERIOD"
mkdir "$dest"
phase() {
  python3 scripts/first_trials.py --pid "$PID" --port 18082 --allow-ram-cache \
    --slot "$SNAP" --cases "$CASE" --mode "$PERIOD" --timeout 450 \
    --epoch "$1" --schedule "$2" --out "$dest/$3.jsonl" \
    --faults "$dest/$3.faults.csv" --quota "$dest/$3.quota.csv"
}
phase 1 "$warm" learn
phase 10 "$seq" exposure
```

Save the numeric decision counters and shut down each replica before the next. The published questions are for reproducing these measurements. Use a different withheld set to test generalization.
