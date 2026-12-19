# Separating the fifth-draft decision from transfer and wait costs

[Client results](../../docs/verification.md) · [Lab evidence](../../measurements/verify-waits/README.md) · [Recompute](../../analysis/verify_waits.py)

Use the previous [host verification profile](../verification/README.md) with the same target, DSpark, single-client schedule and 132K history. The second trial controls whether the existing cost scheduler can submit a fifth draft without an extra veto. Removing the veto never grants an acceptance. The target still verifies every submitted proposal.

## Variants

| WAITS_PROFILE | Additional fifth veto | Device-to-host down output | Completed reads |
|---|---|---|---|
| old | On | Kernel stores to mapped host rows | Collect when the next tile is unavailable |
| plain | Off | Same mapped stores | Same completion loop |
| dma | Off | One contiguous copy per eligible layer | Same completion loop |
| pump | Off | Same contiguous copy | Also poll while tiles remain |
| audit | Off | Same copy plus independent mapped reference | Same extra polls plus 24 read checks |

[install77.py](install77.py) adds two opt-in paths. The contiguous copy writes the down output to a separate part of existing device scratch. A copy on the same stream then transfers those rows into the same mapped destination. The original stream fence and ordered expert reduction still protect all reads. The audit launches the original mapped kernel separately and compares the complete byte ranges before release.

The CPU variant tries a nonblocking Linux AIO harvest at tile tickets 15, 47, 79 and so on within a layer. The same serialized collector validates the completion, publishes the selected row and marks its dependencies. It makes no extra weight requests. An empty poll immediately gives the worker its next tile. Existing blocking collection drains outstanding work when the next tile is unavailable.

## Build and run

Start from a **private copy** of the previous verification tree before compiling. The CPU installer accepts only the pinned source. Use a new device output path, as in the [verification recipe](../verification/README.md#build-from-the-previous-source).

```bash
python3 experiments/verify-waits/install77.py cpu "$SRC/ggml/src/ggml-cpu"
cmake --build "$BUILD_DIR" --target llama-server -j 4
RESIDENCY_BUILD=first-use FIRST_USE_VARIANT=balanced \
  S4_BUILD_AGENT_PREFILL=1 S4_BUILD_AGENT_PANELS=1 S4_BUILD_LOOKAHEAD=1 \
  S4_BUILD_SWITCH=1 S4_BUILD_ROUTED_FLOW=1 S4_BUILD_EARLY_IO=1 \
  S4_BUILD_COMPUTE=1 S4_BUILD_VERIFY76=1 S4_BUILD_WAITS77=1 \
  bash experiments/residency/build-device.sh "$PWD/tensor/libs4agent-prefill.so"
PORT=18082 WAITS_PROFILE=plain bash experiments/verify-waits/serve.sh
```

The timed candidate selected by the two familiar prompts was `plain`. The contiguous copy and additional polling were disabled for all nine fresh measurements. The server used the same instrumented binary for the three experimental variants. Start a new private process for every case and stop it before the next. For the separate timer-off repeat, set `WAITS_PROFILE=old VERIFY_TIMERS=0` and use `x01` with a new server. Keep the repeat separate from first-exposure results. Use the [client recipe](../../measurements/verification/README.md#client-procedure) and the [new questions](../../scripts/fresh_wait_cases.py).
