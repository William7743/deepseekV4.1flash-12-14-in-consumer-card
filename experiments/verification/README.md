# Reducing target verification cost on one MTT S4000

[Client results](../../docs/verification.md) · [Raw records](../../measurements/verification/README.md) · [Recompute](../../analysis/verification.py) · [Follow-up](../verify-waits/README.md)

This is a research build for DeepSeek V4.1 Flash 1214 Q2_K_S, DSpark and one greedy client. It assumes one active CPU graph, one device stream owner per submission and the measured six-expert, 40-layer layout. Use a disposable replica. The ordinary launcher is unchanged.

## What executes

1. **Publish each CPU activation once.** [panel76.h](panel76.h) prepares the Q8_K activation rows before their first consumer. Gate and up share the 20-block panel for a position. The last dependency of an expert publishes its nine-block down panel after activation and re-quantization. Tiles reuse those panels. The existing acquire and release operations on the job queue keep the rows immutable while a tile is reading. Paired-row integer products, floating-point lane order and the final reduction stay the same.
2. **Read routed output where it landed.** [route76.cuh](route76.cuh) validates the slot order and synchronizes the existing MUSA stream. [host76.h](host76.h) then supplies pointers to the mapped host rows or to private CPU results. Workers multiply by the original routing weights and add the six terms in the original order. The submitting thread retains the device mutex until the last read barrier. Layout mismatches fall back to the normal completion path. A diagnostic copy rechecks the ordered sum in audit mode.
3. **Reduce repeated coordination.** Once the leader has validated the group map, peers can skip their own scan of the 384 experts. The route path keeps its producer barrier and avoids a second one before the sum. [tiny76.h](tiny76.h) runs selected short chains of small F32 operations in order on the graph leader. Views carry no work. A hyper-connection combination ends the chain before a pending attention result can be consumed. The ordinary graph barrier still publishes its output. A graph with few input rows can include a prompt tail. The analysis excludes those prefill rows.
4. **Optional device pairing.** When two activations route to the same physical expert, the MUSA kernel can read one weight tile for both. The mixed kernel preserves the output indices of singles and pairs. The normal comparison did not select this option. The separate audit compared the paired and unpaired output rows byte for byte and checked CPU panels against the reference dot kernel.

The [timing overlay](probe76.py) records graph-leader clocks. The leader may wait for another core, a device transfer, or an outstanding read while inside a node. Barrier time overlaps the recorded operator time. The `join` field includes route completion, shared projection collection and bookkeeping. It is not a device-only timer. The `idle` field includes time sampling the publication slot and handling completions. The instrumentation does not measure PCIe utilization or independent kernel duration.

## Build from the previous source

Start with the [host cache build](../rattle-reserve/README.md) in a private working tree with the [Rattle policy](../rattle-policy/README.md) installed. Use the same MUSA toolkit and an AVX-512 VNNI host. The installers verify the input digests before editing. The historical `s47-sum.h`, `pc-kernel.h` and `s51-tail.h` come from the routed-flow, pass-cost and async-experts overlays. Run from this repository root. The device script requires a new output path, so keep the prior build in its own checkout.

```bash
python3 experiments/verification/install76.py cpu "$SRC/ggml/src/ggml-cpu"
cmake --build "$BUILD_DIR" --target llama-server -j 4

RESIDENCY_BUILD=first-use FIRST_USE_VARIANT=balanced \
  S4_BUILD_AGENT_PREFILL=1 S4_BUILD_AGENT_PANELS=1 S4_BUILD_LOOKAHEAD=1 \
  S4_BUILD_SWITCH=1 S4_BUILD_ROUTED_FLOW=1 S4_BUILD_EARLY_IO=1 \
  S4_BUILD_COMPUTE=1 S4_BUILD_VERIFY76=1 \
  bash experiments/residency/build-device.sh "$PWD/tensor/libs4agent-prefill.so"
```

The standalone CPU check uses the existing many-row and paired-row headers. It compares 12 combinations, two matrix shapes times six active widths, with eight tiles per shape. The small clock measurements were run in fixed order and are useful only as a sanity check.

```bash
gcc -O3 -march=native -std=gnu11 -I"$SRC/ggml/src/ggml-cpu" \
    experiments/verification/check_panel76.c -o "$LAB/check-panel"
"$LAB/check-panel"
```

## Run

Keep the [compute environment](../compute/README.md#run-the-comparison). The selected profile is `host`. Each mode still uses the expanded host cache with page preparation, the original token budgets and the Rattle fifth-position gate.

| VERIFY_PROFILE | Behavior |
|---|---|
| old | New binary with the additional switches off and target clocks on |
| host | Reuse CPU panels, consume mapped GPU rows directly and reduce synchronization |
| pair | Same as host plus paired expert tiles on MUSA |
| audit | Same as pair plus duplicate checks for GPU outputs, CPU rows, reduction and 24 direct reads |

```bash
PORT=18082 VERIFY_PROFILE=host bash experiments/verification/serve.sh
```

The initial meter process used the previous tree with only `probe76.py` applied and `S76_CLOCK=1`. That diagnostic has separate library hashes. It supplied the two familiar questions for calibration. The matched control and candidate used identical libraries and timing switches. See the [frozen order](../../measurements/verification/frozen76.json) and the [client recipe](../../measurements/verification/README.md). The two calibration tasks and the installed four-position profile are excluded from the matched speed calculation.
