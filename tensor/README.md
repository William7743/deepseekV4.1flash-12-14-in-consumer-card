# Tensor profile for the MTT S4000

This optional build is specific to the 1214 Q2_K_S weight shapes, one MUSA mp_22 device, Linux with AVX-512 VNNI, and a single user slot. The [weight guide](../docs/reproduce.md#2-weights) defines MODEL and DRAFT. The measured setup used a 48 GiB card, a 100 GiB host limit, MUSA 5.2 and a 14-thread pool.

## Build from the repository root

```bash
git clone https://github.com/ggml-org/llama.cpp.git vendor/llama-tensor
git -C vendor/llama-tensor checkout --detach 1f073164f92910765f9d4bbb1813af7b911f0d12
bash tensor/build.sh vendor/llama-tensor
bash bridge/build.sh
S4_LARGE_TEST=1 bash tensor/check.sh
```

Keep this checkout and build directory separate from the old hybrid profile. The patch series and shared library interface are different. The large-slot test exercises device offsets beyond four gigabytes. See the recorded [file checksums](../measurements/tensor/tensor-build-manifest.json) and [numerical checks](../measurements/tensor/release-numeric.txt).

## Serve one profile at a time

```bash
export LEAN_PACK=1 PORT=18081 THREADS=14 CPU_LIST=32-63
bash tensor/serve.sh tensor
```

Set the CPU mask to match the inference socket on the actual machine. Use the `tensor` profile for the ordinary probes. Select `tensor-wide` for the matched local AgentX excerpts that use the earlier wide prefill rule. The `compat` and `compat-wide` profiles keep the older expert page policy. The diagnostic `cpu-order` profile can change generated answers. The `verify` profile compares selected CPU and GPU results and can use extra memory.

The server binds to loopback. The context limit is a configuration value. A short request does not validate a million-token workload. Inspect TTFT, the speed after the first event and the P95 streaming gap separately.

## Source map

| File | Responsibility |
|---|---|
| [tensor-q2.cuh](tensor-q2.cuh) | 16-row two-bit weight layout and integer matrix instructions |
| [experts.mu](experts.mu) | Admission, route groups, host residency checks and paired gate/up dispatch |
| [q8.mu](q8.mu) | Dense Q8 matrix kernels and compatibility with the previous per-row reduction order |
| [rows.mu](rows.mu) | Linked output projections and early shared-expert work |
| [s4-many.h](s4-many.h) | AVX-512 VNNI dots for positions sharing an expert |
| [s4-paging.h](s4-paging.h) | Linux mapping hints for CPU-selected weights |
| [instrument.patch](instrument.patch) | Optional lead-worker operation timing for a separate research build |

Use [the short client](../scripts/bench.py), [the longer coding probe](../scripts/extended.py) or [the held-out checks](../scripts/heldout.py) in a second terminal. Each accepts `--port` and a fresh `--out` path. The two streaming clients also accept the local `--server-pid` to count process storage reads.

## Optional 6,144-wide projection offload

Two layers have an additional Q8_0 matrix with 6,144 inputs and 25,600 output rows. The optional `tensor-engram` profile dispatches 20,480 rows of each to the GPU. It leaves the other 5,120 rows on the host. The order within each row follows the prior CPU arithmetic. `tensor-wide-engram` combines the same split with the seeded AgentX prefill rule. Plain `tensor` and `tensor-wide` keep those projections on the CPU.

The [extended manifest](../measurements/tensor/engram-manifest.json) identifies the code for this option. The original 35-file manifest belongs to the first tensor revision, f5d9112. The [extended log](../measurements/tensor/engram-numeric.txt) records numerical tests of both the 20,480-row slice and the entire matrix at all batch sizes from one through six.

After six settling requests in [the alternating check](../measurements/tensor/engtest.jsonl), each configuration served eight scored replies with unchanged text and no storage reads. The CPU-only placement for these two layers recorded 63.20 ms median ITL and 15.85 tokens/s. The 80% split recorded 61.90 ms and 16.20 tokens/s. The split improved five of eight paired intervals. The [AgentX run](../measurements/tensor/agentx-engram.json) recorded 268.80 ms mean ITL, while the earlier [tensor-wide run](../measurements/tensor/agentx-final.json) recorded 257.83 ms. Keep the two configurations separate when comparing workloads.
