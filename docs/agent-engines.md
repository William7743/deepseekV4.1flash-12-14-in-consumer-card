# Testing the original GGUF files on another engine

We kept the six DeepSeek V4.1 Flash 1214 Q2_K_S files and the matching DSpark companion unchanged. The [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/tree/20a6c52eeb975c46157569e4d4039922b697f15b) CPU build completed two direct HTTP replays. The two measured replies had different text hashes from the reference in both replays. This excludes them from the same-answer speedup table.

## The draft and template each needed a separate check

The upstream CPU build opened the target and then required an absent `dflash.attention.indexer.head_count` field. The draft has three uncompressed sliding-window stages and provides no such indexer. The [loader change](../experiments/agent/engines/ik-draft.patch) restricts the three required indexer fields to the models that need them. It retains the existing validation of uncompressed draft stages. It creates no new weight or metadata files. The server then reported an active two-position DSpark draft with a 128-token cross-context. Its slot was configured for 147,456 positions. The full input length still requires a separate end-to-end test.

A generated eight-token [canary](../measurements/agent-ttot/engines/ik-canary.json) confirmed draft proposals and a complete streamed reply. We then replayed the three archived AIPerf requests through the same [HTTP client](../scripts/agentx_pair.py). The engines can render identical messages differently. For a simple user message, the default ik template omitted the leading BOS marker and the closing thinking marker. Turning on `--jinja` made the two servers return matching prompt strings and token ID sequences for all three requests. The reference measurement uses the same payload digests and lengths as the [earlier AgentX run](agent-ttot.md).

| ik CPU setting | Prompt lengths | Cache reuse | Warm-up TTOT | First TTOT | Second TTOT | Pair elapsed | Pair reads |
|---|---|---|---:|---:|---:|---:|---:|
| [Default template](../measurements/agent-ttot/engines/ik-default.jsonl) | 460, 397, 397 | 0, 0, 392 | 109.19 s | 156.45 s | 161.84 s | 161.89 s | 222.91 GB |
| [Jinja template](../measurements/agent-ttot/engines/ik-jinja.jsonl) | 462, 399, 399 | 0, 0, 394 | 110.18 s | 144.00 s | 153.19 s | 153.25 s | 233.87 GB |

The default-template attempt followed the canary and overlapped other diagnostic work. Its measurements describe a failed compatibility check. For the Jinja attempt we stopped the first ik service and paused compilation. An idle primary service remained resident. The reference process reused 1 and 395 tokens in the measured pair. The ik Jinja process reused 0 and 394. Matching the prompts alone does not ensure matching state, computation or generated text. Both ik processes shut down cleanly.

## Repeat in a separate checkout

Use an isolated checkout of the linked revision, with a fresh build directory. These commands invoke the CPU only. Set MODEL and DRAFT to the [existing GGUF files](reproduce.md#2-weights). Adjust the CPU set to the machine. The client expects a separate local port.

```bash
: "${IK:?Path to the pinned ik_llama.cpp checkout}"
git -C "$IK" apply --check "$PWD/experiments/agent/engines/ik-draft.patch"
git -C "$IK" apply "$PWD/experiments/agent/engines/ik-draft.patch"
cmake -S "$IK" -B "$IK/test-cpu" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_CURL=OFF \
  -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_SERVER=ON
cmake --build "$IK/test-cpu" --target llama-server -j 7
OMP_NUM_THREADS=14 taskset -c 32-63 "$IK/test-cpu/bin/llama-server" \
  --host 127.0.0.1 --port 18083 --parallel 1 -m "$MODEL" -a DeepSeek-V4.1-Flash-1214-Q2_K_S \
  -c 147456 -t 14 -tb 14 -b 8192 -ub 512 --jinja --reasoning off --flash-attn on --swa-compress \
  --dsv41-replay-keep 256 --defer-experts --defer-ple --no-warmup --no-kv-offload \
  --prefetch-experts --prefetch-experts-threads 4 --spec-type dspark:n_max=2,n_min=0,p_min=0.0 \
  --model-draft "$DRAFT" -td 14 -tbd 14
```

From a second shell, point EXPORT at the previous local AIPerf export. The template comparison reads only the local reference and candidate endpoints. The CPU measurements used 18083 for the default-template run and 18084 for the Jinja run.

```bash
python3 experiments/agent/engines/compare_templates.py --raw "$EXPORT" --candidate 18083
python3 scripts/agentx_pair.py --raw "$EXPORT" --server-pid "$IK_PID" --port 18083 --out local-ik.jsonl
python3 analysis/agent_engines.py
```

## vLLM on this machine

The [installed registry](../measurements/agent-ttot/engines/vllm.json) rejected the GGUF format after loading general plugins. The environment had vLLM 0.29.1.dev0+g98dff2a.d20260924.musa and gguf 0.10.0. Its gguf constants lacked the deepseek41 architecture. The external GGUF plugin was absent. We did not replace the system packages or convert the target.

The [vLLM GGUF guide](https://docs.vllm.ai/en/stable/features/quantization/gguf/) documents the external plugin. At the inspected [plugin revision](https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/pyproject.toml), the minimum gguf version is 0.17.0. Its [extension setup](https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/setup.py) uses CUDAExtension and includes a ROCm branch. The [adapter](https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/vllm_gguf_plugin/weights_adapter/transformers.py#L62-L139) has DeepSeek V2/V3 handling. These checks did not establish a compatible path for this MUSA host, target and draft. We report no vLLM throughput. Run `python3 experiments/agent/engines/vllm_loader.py` inside the candidate environment to repeat the registry check.

## Integrated prefill on the primary service

The first [integrated trial](../measurements/agent-ttot/ag3test/2048.jsonl) enabled whole-graph sparse fallback, the extended CPU indexer and GPU scoring. All three 2K requests reproduced the attention pilot's hashes, usage, draft counts and cache counts. The elapsed window rose from 110.35 s to 116.33 s. Reads rose from 100.09 GB to 120.52 GB. This is a 5.4% regression in the observed window. It does not isolate the cause. The [GPU microbenchmarks](agent-kernels.md) measure a narrower piece of work.
