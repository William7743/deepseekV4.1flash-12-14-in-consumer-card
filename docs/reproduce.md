# Reproduce the S4000 experiment

The measurements were taken on one MTT S4000 with a 5.2.0 server driver, MUSA SDK 5.2, Xeon Gold 6430 host, 15 logical cores of CPU quota and 100 GiB of cgroup RAM. The host exposed two NUMA nodes. CPU IDs 32–63 were on the socket used for most tests. Check your own topology with `lscpu -e=cpu,node,core`. The MUSA build requires a compatible Linux x86-64 host and the CPU pack path requires AVX-512 VNNI. The build uses native CPU instructions, so rebuild on the machine that will run the server.

## 1. Build

Use Bash, CMake, Ninja, Git, a recent C++ compiler and the MUSA SDK in /usr/local/musa. The original machine used GNU 11.4. Pinning the revision matters because the patches change internal interfaces.

```sh
git clone https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card.git
cd deepseekV4.1flash-12-14-in-consumer-card
git clone https://github.com/ggml-org/llama.cpp.git vendor/llama.cpp
git -C vendor/llama.cpp checkout --detach 1f073164f92910765f9d4bbb1813af7b911f0d12
bash scripts/build.sh vendor/llama.cpp
bash bridge/build.sh
bash bridge/test.sh
```

The script applies four patches in order and checks each before applying. Use a fresh checkout if you want to rebuild the patch stack. The bridge has a native library entry point and should only be loaded from a trusted local build. The bridge test should end with PASS. Check that the listed device is MUSA0.

## 2. Weights

Use the [pinned ggml-org release](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1214-GGUF/tree/82dd7161eb985b16fb3035f434a359398c3888fa). The six main Q2_K_S shards total 298,014,272,672 bytes. DSpark uses a separate 8,506,279,712-byte file. Keep all shards in the same directory. The optional checksum command scans about 307 GB.

```sh
export WEIGHTS=/path/to/weights
export MODEL="$WEIGHTS/DeepSeek-V4.1-Flash-1214-Q2_K_S-00001-of-00006.gguf"
export DRAFT="$WEIGHTS/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf"
checksums="$PWD/measurements/weights.sha256"
(cd "$WEIGHTS" && sha256sum -c "$checksums")
```

## 3. Serve one profile at a time

The server binds to localhost on port 18081. Set CPU_LIST to a set of allowed cores on the appropriate NUMA node. Pinning to an unsuitable socket can slow down this workload.

```sh
export CPU_LIST=32-63
export THREADS=14
bash scripts/serve.sh bridge
```

- `baseline` puts the output and final 10 layers of routed expert weights on MUSA. `affinity` adds a CPU mask.
- `smooth` keeps the experts on CPU, uses the packed host projections, and runs ordinary decoding.
- `fast` enables two-token DSpark on that layout. `draft5` increases the cap to five and `confidence` adds a threshold of 0.60.
- `bridge` uses the two-token draft and the packed GPU output kernel. SCOPE=0 selects only the head, 1 adds large attention projections, and 2 adds shared experts. Large prefill batches fall back to standard CPU computation for these tensors.

The extra checkpoint trigger is enabled by default in this launcher. Set PREFIX_CHECKPOINT=0 to disable it. The ITL probes turn off request-level prefix caching independently. A successful load does not prove that the full configured context was exercised. Check a normal chat response and the startup logs before benchmarking. Confirm the log says the speculative context initialized when using DSpark.

## 4. Measure from another terminal

```sh
curl -fsS http://127.0.0.1:18081/health
python3 scripts/bench.py --rounds 4 --out results/bridge.jsonl
```

The output path must be new. The standard-library client sends alternating X and Y prompts to a single slot. It logs timing and output hashes, omitting generated text. Stop other traffic while measuring. The original measurements used a requests-based SSE reader on the same machine. The supplied client uses the same event boundaries and has also been exercised on the S4000. Compare hashes, uncached lengths, warmup and storage activity before interpreting a difference.

## Optional microbenchmarks

```sh
bash micro/build.sh
bash micro/measure.sh
gcc -march=native -O3 micro/validcpu.c -lm -o micro/validcpu
./micro/validcpu
export LD_LIBRARY_PATH="$PWD/build/bin:/usr/local/musa/lib:${LD_LIBRARY_PATH:-}"
g++ -std=c++17 -O3 -Ivendor/llama.cpp/ggml/include micro/fullmicro.cpp -Lbuild/bin -lggml -lggml-base -o micro/fullmicro
S4000_Q2_REFERENCE=1 S4_Q2_WARP=1 S4_Q8_DENSE=1 GGML_CUDA_DISABLE_FUSION=1 ./micro/fullmicro 1 10
```

The CPU bandwidth probe has three example affinity masks for the test host. Adapt them to your CPU. The CPU numerical check exercises an extracted copy of the packed dot product. The GPU microbenchmark samples projection rows and returns a failure code if the relative error exceeds its limit. The integrated model should also pass the streaming and output checks.

## Fresh-build check

A fresh clone of [763f28f](https://github.com/William7743/deepseekV4.1flash-12-14-in-consumer-card/tree/763f28f64f00b3742c9091f9cb5f8f6e6514ca79) was built against a clean checkout at the pinned upstream revision. All 354 build steps finished, the executable detected the S4000 and the bridge test passed. The freshly built server ran the bridge profile on an alternate loopback port while the previous service stayed loaded and idle. The configured context was 1,048,576. This check only sent short requests.

The [two records](../measurements/clean-build.jsonl) came from the first X/Y pair with zero reused prompt tokens. Both output hashes match the earlier experiment. The per-request ITLs were 562.51 and 483.90 ms. The second process occupied memory and the weight cache was uncontrolled. This run checks that the published code builds and serves the expected answers. It is unsuitable for comparing warm ITL.
