# Earlier asynchronous expert reads

[Measured results and decision](../../docs/early-io.md) · [Archived inputs and timing records](../../measurements/early-io/README.md) · [Run the audit](../../analysis/early_io.py)

This is an **opt-in research experiment** for the pinned, single-slot Linux backend on an MTT S4000 with MUSA and an AVX-512/VNNI host. The two-question test did not meet the speed or long-return criteria. Existing production launchers retain their original behavior when these switches are absent.

## Execution path

- [graph.py](graph.py) installs [route68.h](route68.h) into DeepSeek V4.1. During graph construction the code checks for dependencies crossing the proposed reordering, including tensor views. It rotates two adjacent node ranges before buffer allocation. The selected graph must have one text sequence, 1–6 positions and all absolute positions below 4,096. The graph reuse check reevaluates this predicate. The same-layer router and the expert arithmetic are unchanged.
- The [device query](cpu-only68.cuh) uses a nonblocking lock on the existing host-side slot table. Only unallocated IDs in a full bank qualify. If the table is unavailable, the loader uses the existing path.
- At a matching gather of the router's top-k IDs, [early68.h](early68.h) validates the gate/up/down sequence and deduplicates IDs. It protects resident hits before allocating missing matrices. Descriptors 0–107 belong to ordinary lookups. The second 108 cover early reads into the same projection pool. The size of the data buffer is unchanged by submission timing.
- [plan68.h](plan68.h) maps each early descriptor to the actual CPU group, checking the layer, expert, matrix and epoch. Completions retire through the existing Linux native AIO collector and publish only to their confirmed owner. A rejected plan drains without publishing work. The old mapped matrix remains available on a failed read. End-of-graph cleanup also handles an aborted graph.
- [submit69.h](submit69.h) adds six optional threads to submit the same list while compute threads continue. It joins before consuming the plan and stops the helpers when clearing the temporary ring. The follow-up uses a separate build, so each comparison gets its own normal-timing control.

The early path is for an already primed, single active graph. Do not enable these process-global queues for concurrent slots or other architectures. The research code has no multi-slot lifetime or contention tests.

## Rebuild

Use a private, fresh checkout per cohort. Start with the [corrected S4000 pass-cost overlay](../pass-cost/README.md#paired-s4000-run) through `apply.py --profile s4000`, stopping before host compilation. Use the upstream revision pinned there. Do not apply the separate, earlier [CPU-only scheduling patch](../early-route/README.md) on top. The original patch was a dependency probe. This version uses a position guard and preserves the graph builder ABI.

Run from this project root. Set `SRC` to the prepared llama.cpp source, `BUILD_DIR` to its dedicated build, and `MUSA_HOME` as in [routed-flow](../routed-flow/README.md#build). The MUSA output path must be new. Keep both versions of each comparison on the same binary.

```bash
python3 experiments/early-io/install.py "$SRC"
# Only for a new build reproducing the Go follow-up
# python3 experiments/early-io/helpers.py "$SRC/ggml/src/ggml-cpu"
cmake --build "$BUILD_DIR" --target llama-server -j 4
RESIDENCY_BUILD=first-use FIRST_USE_VARIANT=balanced \
  S4_BUILD_AGENT_PREFILL=1 S4_BUILD_AGENT_PANELS=1 \
  S4_BUILD_LOOKAHEAD=1 S4_BUILD_SWITCH=1 S4_BUILD_ROUTED_FLOW=1 \
  S4_BUILD_EARLY_IO=1 \
  bash experiments/residency/build-device.sh "$PWD/tensor/libs4agent-prefill.so"
```

The measured host used separate copies of the same verified source files to rebuild selected objects and relink. The [final manifest](../../measurements/early-io/completed68.json) lists the source SHA-256 digests. Compare the graph and host files after installation with the `kick68` or `worker69` entries. A full rebuild can have different binary digests.

## Local checks

On Linux, with an existing disposable `LAB` directory outside the repository, run the two small C tests. They have no model or GPU dependency.

```bash
cc -O2 -std=gnu11 -Wall -Wextra -Werror experiments/early-io/check_plan.c -o "$LAB/check-plan"
cc -O2 -std=gnu11 -Wall -Wextra -Werror -pthread experiments/early-io/check_workers.c -o "$LAB/check-workers"
"$LAB/check-plan"
"$LAB/check-workers"
```

To reproduce [the 12 CPU pairs](../../measurements/early-io/fixture.csv) use the [CPU profile](../pass-cost/README.md#local-model-tests) on a different fresh source tree. Apply the following before compiling and run the second line after compiling. The test generates tiny, randomly initialized models, opens a temporary loopback service, and compares greedy and DSpark token, text and draft records on both sides of 4,096 positions. The recorded input lengths include 4,084, 4,110 and 4,141. This does not exercise the real disk reader.

```bash
python3 experiments/early-io/graph.py "$SRC"
# Build the patched CPU server using the CPU profile instructions.
python3 experiments/early-io/check_graph.py "$SRC" "$BUILD_DIR/bin/llama-server" "$LAB/fixture.csv"
```

## One disposable S4000 process per measurement

Use the same six original Q2_K_S files, matching draft companion and snapshot as in [the long-input guide](../lookahead/README.md#make-the-inputs). Set `MODEL`, `DRAFT`, `BUILD_DIR`, `SLOT_DIR` and `PORT=18082`. The measured host had a 15-core quota and affinity 32–63, with 18 CPU workers. Use a valid CPU range on another host. A restore replaces slot zero. Use a separate temporary server with no user traffic.

| Role | Launcher or settings |
|---|---|
| Installed reference | [Switch-intervals reference for this study](../switch-intervals/README.md), on its own matching build |
| Normal timing | `READ_TIMING=normal` |
| Early submission on graph threads | `READ_TIMING=earlier` |
| Early submission on six helpers | `READ_TIMING=helpers`, second build only |
| Verification | Add `READ_CHECK=1` to the relevant early mode on a familiar question, exclude this process from timings |

```bash
PORT=18082 READ_TIMING=earlier bash experiments/early-io/serve.sh
```

The two experiments keep the prompt cache at 2 GiB and one configured 1,048,576-token slot. No global OS cache flush occurred. In a second terminal, set `PID` to the disposable server PID, `SNAP` to its trusted 132,270-token slot file, `CASE` to its matching request archive, `LAB` to a private absolute path, and `PERIOD` to one label from [the measurement index](../../measurements/early-io/README.md).

```bash
case "$PERIOD" in
  q1xbase|q1xlate|q1xnew) question=q01 ;;
  q2xbase|q2xlate|q2xnew) question=q02 ;;
  r3xbase|r3xlate|r3xflow|r3xnew) question=q03 ;;
  *) exit 2 ;;
esac
dest="$LAB/$PERIOD"
mkdir "$dest"
record_phase() {
  python3 scripts/first_trials.py --pid "$PID" --port 18082 --allow-ram-cache \
    --slot "$SNAP" --cases "$CASE" --mode "$PERIOD" --timeout 450 \
    --epoch "$1" --schedule "$2" --out "$dest/$3.jsonl" \
    --faults "$dest/$3.faults.csv" --quota "$dest/$3.quota.csv"
}
record_phase 1 L,L learn
record_phase 10 "$question,L" exposure
```

Save the server's numeric counters for verification. Keep user content, paths and slot files private. Stop the separate replica after its one period. The public prompts support reproduction. A new first-exposure study needs different prompts frozen before results are observed.
