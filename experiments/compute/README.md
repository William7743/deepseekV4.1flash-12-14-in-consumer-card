# Short-request computation on the MTT S4000

[Client measurements](../../docs/compute.md) · [Run records](../../measurements/compute/README.md) · [Offline audit](../../analysis/compute.py)

This patch is for one DeepSeek V4.1 Flash 1214 Q2_K_S model, one active graph, one stream client and the matching DSpark companion. It assumes Linux, a host with AVX-512 VNNI and DQ, and MUSA on mp_22. It adds no new model files, expert slots or KV truncation. The [earlier-read timing](../early-io/README.md) remains disabled. The short graph retains its earlier selection order.

## Device-resident routed experts

The original GPU path returned the gate and up projections to the CPU. After activation and Q8_K packing, the CPU sent those rows back to the GPU to compute down. For a fully resident route, the new path uses the existing device scratch and stream. The CPU works independently on the other experts.

1. The original placement decision produces assignments. [The device check](device70.cuh) requires a joined gate/up pair, a ready three-projection slot, matching layer, IDs, weights and activation positions, and a short request. Missing eligibility restores the ordinary path. The GPU cannot silently replace a selected expert.
2. [The activation kernel](pack70.cuh) processes one 256-value block per CTA. Each of the eight subgroups nominates a signed maximum. Equal magnitudes select the lowest source index. The kernel writes the Q8_K scale, all 256 quantized bytes and 16 integer sums. The packed result feeds the original nine-block Q2_K down kernel on the same stream. For these rows, only the final down projection normally returns to the host.
3. [The host overlay](install.py) suppresses the redundant CPU activation jobs and worker wakeups on eligible device rows. The existing completion barrier and ordered six-expert reduction remain. Host work uses 16 tiles per projection when at least four CPU groups are present, otherwise 32. The larger tiles amortize activation staging and queue operations. The dependency count scales with the chosen tile count.
4. In verification mode the bridge also returns the original gate/up intermediates and Q8_K blocks. The CPU compares packed bytes with its existing calculation. Independent recomputation also checks final routed values and the subsequent ordered reduction.

The two activation implementations, [device](gate70.cuh) and [vector host](vector70.h), are specialized for finite inputs and this checkpoint's clamp of 10. They use 32 intervals per exponent and scaled cubic coefficients from [Arm optimized-routines](https://github.com/ARM-software/optimized-routines/blob/master/math/exp2f_data.c), under [Arm's MIT terms](ARM-LICENSE). The numerical comparison targets the test host's scalar libm and nearest rounding. The server used glibc 2.35. Different math libraries, compiler settings and rounding modes can change results. The checks establish equality for the tested samples only.

## Shared dense projection and synchronization

[The new dense path](dense70.cuh) reuses the shared expert's original Q8_0 input and packed weights. Its 72-block down projection runs with two warps and ordered floating-point accumulation. The leader starts the projection before completing the routed branch. It joins just before the existing graph barrier and releases scratch before another graph node can use it. GPU activation packing can proceed independently on the expert stream. The shared output remains private until the consumer becomes live.

## Build

Use the [earlier I/O instructions](../early-io/README.md#rebuild) through the corrected pass-cost overlay and the early-io host installation. Stop before compiling. Use the primary version of early-io and leave its optional helper installer out. The source is pinned to [llama.cpp 1f07316](https://github.com/ggml-org/llama.cpp/tree/1f073164f92910765f9d4bbb1813af7b911f0d12). From this project root, use a fresh source and build directory.

```bash
python3 experiments/compute/install.py cpu "$SRC/ggml/src/ggml-cpu"
cmake --build "$BUILD_DIR" --target llama-server -j 4
RESIDENCY_BUILD=first-use FIRST_USE_VARIANT=balanced \
  S4_BUILD_AGENT_PREFILL=1 S4_BUILD_AGENT_PANELS=1 S4_BUILD_LOOKAHEAD=1 \
  S4_BUILD_SWITCH=1 S4_BUILD_ROUTED_FLOW=1 S4_BUILD_EARLY_IO=1 \
  S4_BUILD_COMPUTE=1 \
  bash experiments/residency/build-device.sh "$PWD/tensor/libs4agent-prefill.so"
```

The device build script applies the overlay in a temporary directory and requires a new output path. The measured instance used a private replica of the previous build, relinking the modified translation units. The [source manifest](../../measurements/compute/guard70.json) records the ten relevant output files. Compare normalized LF sources. A different toolchain may produce different binary digests.

### Individual numerical checks

Use a private `LAB` directory outside the source tree. The standalone device check uses the project root's Q2_K/Q8_K structs. Place the check one level below the root, next to a matching `hybrid/q2.cuh` tree, or use the temporary structure in the commands below.

```bash
cc -std=gnu11 -O3 -march=native -fno-builtin-expf experiments/compute/check_vector.c -lm -o "$LAB/check-vector"
g++ -std=c++17 -O3 -march=native -ffp-contract=off -fno-builtin-expf experiments/compute/check_gate.cpp -o "$LAB/check-gate"
"$LAB/check-vector"
"$LAB/check-gate"
mkdir "$LAB/probe" "$LAB/hybrid"
cp hybrid/q2.cuh "$LAB/hybrid/"
cp experiments/compute/{gate70.cuh,pack70.cuh,check_pack.mu} "$LAB/probe/"
mcc -O3 -Od3 -std=c++17 -x musa -mtgpu --cuda-gpu-arch=mp_22 -I"$MUSA_HOME/include" -fPIC \
  -c "$LAB/probe/check_pack.mu" -o "$LAB/probe/check_pack.o"
g++ "$LAB/probe/check_pack.o" -L"$MUSA_HOME/lib" -lmusart -o "$LAB/probe/check_pack"
LD_LIBRARY_PATH="$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}" "$LAB/probe/check_pack"
```

## Run the comparison

Set the same model, draft, build and snapshot variables as in the [single-slot instructions](../early-io/README.md#one-disposable-s4000-process-per-measurement). Use the same candidate libraries for all three compute modes. The separate installed reference is the [switch-intervals release](../switch-intervals/README.md). Use an isolated server on loopback. A restore replaces slot zero.

| `COMPUTE_MODE` | Execution |
|---|---|
| `control` | Original compute scheduling, ordinary read timing |
| `dense` | Deferred shared projection, ordered Q8 down, vectorized host activation and larger CPU tiles |
| `fused` | All dense-mode changes plus device-resident routed gate, up, activation, Q8_K and down |
| `verify` | Same as fused with duplicate reference work, exclude from speed estimates |

```bash
PORT=18082 COMPUTE_MODE=fused bash experiments/compute/serve.sh
```

Start a fresh process for every entry in the [schedule](../../measurements/compute/frozen70.json). The public prompts permit reproduction. A new first-exposure study needs new inputs frozen before testing. Use the private 132,270-token slot file and corresponding two-request archive. Set `PERIOD` to the run tag and `PID` to the disposable server PID. From a second terminal run the following.

```bash
[[ "$PERIOD" =~ ^k([1-3])x(base|control|new)$ ]] || exit 2
question=k0${BASH_REMATCH[1]}
dest="$LAB/$PERIOD"
mkdir "$dest"
phase() {
  python3 scripts/first_trials.py --pid "$PID" --port 18082 --allow-ram-cache \
    --slot "$SNAP" --cases "$CASE" --mode "$PERIOD" --timeout 450 \
    --epoch "$1" --schedule "$2" --out "$dest/$3.jsonl" \
    --faults "$dest/$3.faults.csv" --quota "$dest/$3.quota.csv"
}
phase 1 L,L learn
phase 10 "$question,L" exposure
```

Use `u02` in place of the question for the four development periods. Stop each temporary server after its assigned period. Keep slot files and raw server logs private. The published study retains only digests, timing arrays, usage and numeric counters.
