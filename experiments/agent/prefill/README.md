# Prefill for branching agent workflows

[Four-tile AMX and dense transfers](../panels) · [Tool task](../../../docs/agent-workflows.md) · [Trace of the bottlenecks](../../../docs/agent-tool-trace.md) · [Verification data](../../../measurements/agent-ttot/prefill) · [Audit](../../../analysis/agent_prefill.py)

The model and draft files stay fixed. The experiment targets the two expensive parts visible in the S4000 trace, routed Q2_K experts and dense Q8_0 projections. The reference is the balanced [first-use build](../../first-use/README.md). This version changes the private hybrid ABI from 4 to 5. Always rebuild the CPU and device libraries together.

## What was verified

These four diagnostic processes used the six original Q2_K_S shards, the matching DSpark file and one slot. Each active check compares the bytes of FP32 outputs to the corresponding host implementation. The device counts routed rows, which have different widths. The CPU counters count individual elements and are printed periodically. Their final visible values are lower bounds.

| Checks enabled | Physical limit | Verified GPU rows | Verified CPU output elements, at least | Outcome |
|---|---:|---:|---:|---|
| [Grouped experts](../../../measurements/agent-ttot/prefill/group) | 512 | 509,091 | — | Two successful log tasks. The edit repeated its first read. |
| [Grouped experts and AMX](../../../measurements/agent-ttot/prefill/amx) | 512 | 522,699 | 5,461,619,456 | Both log tasks and the three-request replay completed. |
| [Grouped experts and AMX](../../../measurements/agent-ttot/prefill/large) | 2,048 | 248,610 | 4,674,059,264 | The log task passed. The replay's first reply changed. |
| [Host Q8_0](../../../measurements/agent-ttot/prefill/host8) | 512 | — | 3,424,715,264 | The log task passed. The replay's first reply matched the 512 AMX check. |

No checked output differed. The fourth run also assigned 221,427 grouped rows with GPU comparison off. Those rows are excluded from the verified total. Run `python3 analysis/agent_prefill.py` from the repository root to check the receipts. These timings include redundant computations, and some runs overlapped compilation. They are unsuitable for selecting a faster kernel.

Increasing the physical batch limit changes how the engine partitions the input. The same 2,052-token request produced different 28-token output digests at 512 and 2,048. The 86-row task's function and both final messages matched at both limits, although the larger run reused one token on its first request. Keep the 512 reference for exact-output comparisons. A successful tool task under a different partition is a functional result.

## How the paths work

* The [grouped kernel](group.cuh) runs on a resident expert with at least eight positions when the CPU confirms eligibility for the tiled Q2_K path. Up to eight routed positions share a 16-row weight tile. The kernel retains both FP16 scales, integer correction sums and the two FP32 fused operations. No prefill path substitutes a decode dot product at the eight-position threshold. The output can use a separate device buffer and stream-ordered copy.
* The [AMX implementation](s4-amx.h) expands a 2-bit code and its 4-bit scale to a byte in the range 0–45. It splits a signed activation sum into unsigned low and signed high bytes, computes two AMX correction products and recombines the integers before applying the scales. Workers request Linux tile permission and use the same 64-row partition as the pinned tiled implementation. A worker that cannot use AMX retains the host path.
* The [AVX-512 VNNI implementation](s4-host8.h) reuses eight weight rows across four input positions. It compensates for the unsigned dot operand and preserves the reference order of eight independent float accumulators and three reduction steps. The [host guard](s4-host8-run.h) checks the mapped layout, shape, scratch size and the exceptional activation value −128, with a fallback to the original operation. Only one active graph and one immutable model per process have been tested.
* The larger route arrays can hold six assignments per position at 2,048 positions. The attention indexer splits these requests into pieces of at most 512. The existing continuation implementation still handles the long-context attention path. Verification of individual matrix products does not establish invariance to changes in batch partitioning, placement or cache state.

## Build in an isolated installation

Use Linux x86-64 with AVX-512 VNNI, AMX INT8 and an S4000 with MUSA 5.2. Follow the [first-use instructions](../../first-use/README.md#build-two-installations) in a separate copy **through** `bash experiments/first-use/apply.sh "$src"`. Use the pinned source and keep the reference build intact. Continue from this repository's root. Set `BUILD_DIR` to the independent build for this copy.

```bash
set -euo pipefail
umask 077
p=experiments/agent/prefill
bash "$p/apply.sh" "$src"
cmake -S "$src" -B "$BUILD_DIR" -DCMAKE_C_FLAGS="-mamx-tile -mamx-int8"
cmake --build "$BUILD_DIR" --target llama-server -j 8
RESIDENCY_BUILD=first-use FIRST_USE_VARIANT=balanced S4_BUILD_AGENT_PREFILL=1 \
  bash experiments/residency/build-device.sh "$PWD/tensor/libs4agent-prefill.so"
bash "$p/check.sh" "$src" "$BUILD_DIR" "$PWD/agent-matrix-checks"
```

The last step uses synthetic matrices. It compares the two Q2_K implementations with ggml's tiled operator and the Q8_0 implementation with llamafile's Q8_0 multiplication. These checks take a new output directory. The default affinity is 32–63 and the tests use 14 workers. For the measured overlay, only the replacement ggml-cpu.c translation unit needed the AMX flags. The original reference used `-march=native` on the Xeon 6430.

## Serve and audit a test process

Set `MODEL`, `DRAFT` and `BUILD_DIR` to absolute paths. Use a dedicated loopback port and keep private request material, logs and snapshots outside the repository. A restart clears the placement history. The default logical batch is 16,384. For a diagnostic, choose `AGENT_VERIFY=group`, `amx`, `host8` or `all`. Use `off` for latency trials.

```bash
export BUILD_DIR MODEL DRAFT PORT=18082 CACHE_MIB=2048
export AGENT_UBATCH=512 AGENT_VERIFY=all
lab="$(mktemp -d)"
bash experiments/agent/prefill/serve.sh >"$lab/server.log" 2>&1 &
PID=$!
echo "$PID $lab"
```

After successful loading, run the client against that process. The private log contains the final grouped verification count after a clean server shutdown.

```bash
python3 scripts/agentx_tools.py --server-pid "$PID" --port "$PORT" --rows 86 --out "$lab/tools86.jsonl"
python3 analysis/agent_tools.py "$lab/tools86.jsonl"
kill -TERM "$PID"
wait "$PID"
python3 experiments/agent/prefill/counters.py "$lab/server.log"
```

The four recorded processes used successive versions of the same paths. Group and AMX trials predate the dense Q8_0 path. The first two also predate the expansion of the route arrays. Use the final version's switches to exercise these checks. All four records are separate from the earlier [wide verification screen](../../../measurements/agent-ttot/tools/verify-wide).
