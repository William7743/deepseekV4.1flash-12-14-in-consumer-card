# Sharing expert weights and returning dense rows

The [tool trace](../../../docs/agent-tool-trace.md) identified routed experts and dense projections as two expensive parts of a coding agent request. These experiments extend the [prefill kernels](../prefill). They preserve the model files and compare float outputs before timing the complete request. The numbers below are **component measurements**. They do not predict the latency of a reply.

## Reuse the unpacked Q2_K weights

Each weight tile has 16 output channels. The [host change](host.patch) transposes the activation bytes with AVX-512, unpacks the weights once and uses them across as many as four 16-position tiles. This gives each worker a set of up to 64 routed positions. It also transposes the FP32 results before storing contiguous rows. Partial tiles use the same map and store only the requested positions. A group size of one still includes both transposes.

The [four-tile run](../../../measurements/agent-ttot/panels/sweep4.csv) covered both projection directions and one or twelve experts. The harness executes one untimed pair and five timed pairs per shape with 14 workers. The previous AMX implementation runs first in each pair. Each ratio divides its median time by the new kernel's median on the same input. All 71,136,768 outputs compared equal across 58 shapes. [Two tiles](../../../measurements/agent-ttot/panels/sweep2.csv) and [one tile](../../../measurements/agent-ttot/panels/sweep1.csv) also passed. Fixed order and the small samples limit the precision of these timings.

| Positions per expert | Shapes | Faster with four tiles | Median ratio |
|---|---:|---:|---:|
| 8–16 | 12 | 12 | 1.54× |
| 17–64 | 22 | 22 | 1.86× |
| 65–2,048 | 24 | 24 | 1.92× |

## Transfer the prefix in one copy

The [MUSA dense kernel](s4-wide8.cuh) reads the Q8_0 weights already packed for decode. Each group of eight lanes maintains the eight FP32 chains of the host operator, including the same reduction order. The graph leader handles a prefix of rows on the S4000. The other workers [compute the disjoint suffix](s4-wide8-host.h). A missing backend or a rejected allocation before launch falls back to the full CPU operation. This path requires one active graph and an immutable model.

The original transfer used a pitched copy for every set of partial rows. The revised path copies to a contiguous, reusable pinned host buffer and scatters the rows on the leader. Allocation failure preserves the pitched copy. The [transfer experiment](../../../measurements/agent-ttot/panels/transfer.csv) warmed each path once and then used the order original, revised, revised, original. The table shows the median of two resident calls per path at 512 positions. Each time includes input packing, kernel work, the return transfer and any host scatter. The CPU reference column in the raw file measures a complete multiplication and is excluded from the comparison.

| Projection | Width | Device rows per group | Groups | Pitched, ms | Contiguous, ms |
|---|---:|---:|---:|---:|---:|
| Query | 1,280 | 19,664 of 32,768 | 1 | 46.64 | 20.40 |
| Output A | 4,096 | 640 of 1,024 | 8 | 262.95 | 39.04 |
| Output B | 8,192 | 3,072 of 5,120 | 1 | 46.25 | 21.41 |

The synthetic A test uses 640 rows. In the server a 60% split rounds to 608 rows in units of 16. All 12 shapes at 65, 130, 512 and 2,048 positions passed, including a check that rows reserved for the CPU were untouched. The [earlier dense sweep](../../../measurements/agent-ttot/panels/wide8.csv) used the original copy. It checks seven launch configurations on smaller inputs and additional edge cases.

## Audit the results

| Matrix suite | Cases | Float values compared | Mismatches |
|---|---:|---:|---:|
| [Single-tile AMX](../../../measurements/agent-ttot/panels/amx.csv) | 34 | 28,760,576 | 0 |
| [Host Q8_0](../../../measurements/agent-ttot/panels/host8.csv) | 66 | 132,760,576 | 0 |
| [Grouped GPU experts](../../../measurements/agent-ttot/panels/gpu.csv) | 62 | 75,739,648 | 0 |
| Dense sweep | 138 | 405,720,608 | 0 |
| Transfer experiment | 72 | 460,459,680 | 0 |

The first three suites use the [previous check script](../prefill/check.sh). These counts describe comparisons, including repeated inputs. They do not imply independent samples.

* [Dense check](../../../measurements/agent-ttot/panels/gtest51) ran the four-line log task and a 2,052-token replay. All three tool responses and the replay's output matched the earlier host check.
* [Two log tasks](../../../measurements/agent-ttot/panels/abcheck57x512) used seeds 219 and 113 with 86 lines. Both completed correctly. Their combined counters report 512,568 verified GPU expert rows, at least 4,341,122,048 AMX outputs and at least 5,024,743,936 dense outputs. The device prefix is included in the dense count. The first task used all four paths plus the pitched dense split. The second turned the split off. The seven numbers in the plan identify a test-only runtime mask, dense mode, three percentages, the expert threshold and a sequence number. Bits 1, 2, 4, 8 and 16 select grouped experts, AMX, host Q8_0, four-tile AMX and dense splitting. The diagnostic binary printed the effective configuration after each change.
* [Full check with the revised transfer](../../../measurements/agent-ttot/panels/verify60) matched the four-line log task and the 2,052-token replay with the same cache counts. There were 221,427 verified GPU expert rows, at least 3,018,406,400 AMX outputs and at least 3,424,715,264 dense outputs including 1,397,078,368 on the device. A single low-priority CPU compilation overlapped this diagnostic.
* Synthetic checks covered only the listed matrices. The server diagnostics compare the computed FP32 values during inference. Timings with verification enabled include extra reference work and are unsuitable for release selection.

Run `python3 analysis/agent_panels.py` from the repository root. It audits all matrix suites and checks the tool receipts, cache state and replay output. The [test cases](../../../analysis/test_agent_panels.py) also require the correct order for the paired measurements.

## Build and check a separate copy

Follow the [prefill build](../prefill/README.md#build-in-an-isolated-installation) through its host patch. Keep the previous installation separate. In the new copy, use the same pinned source checkout, compiler and MUSA SDK. Choose a new output directory for each check. The script checks the input and output file hashes.

```bash
set -euo pipefail
umask 077
p=experiments/agent/panels
bash "$p/apply.sh" "$src"
cmake -S "$src" -B "$BUILD_DIR" -DCMAKE_C_FLAGS="-mamx-tile -mamx-int8"
cmake --build "$BUILD_DIR" --target llama-server -j 8
RESIDENCY_BUILD=first-use FIRST_USE_VARIANT=balanced S4_BUILD_AGENT_PREFILL=1 \
    S4_BUILD_AGENT_PANELS=1 bash experiments/residency/build-device.sh "$PWD/tensor/libs4agent-prefill.so"
bash "$p/check.sh" "$src" "$BUILD_DIR" "$PWD/panel-checks"
```

Set the paths and isolated loopback port as in the [prefill launch](../prefill/README.md#serve-and-audit-a-test-process). Use `AGENT_PANELS=host` for four-tile AMX without dense splitting. Use `AGENT_PANELS=split` to add the revised transfer for blocks of at least 128 positions. The four-tile change is compiled into this variant. To return to the single-tile implementation, restart the original build.

```bash
export AGENT_PANELS=split AGENT_UBATCH=512 AGENT_VERIFY=all
bash experiments/agent/prefill/serve.sh
```
