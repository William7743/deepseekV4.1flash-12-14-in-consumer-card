# Which engine can run this checkpoint?

**Compatibility check on 17 December 2026.** The test target was the [ggml-org DeepSeek V4.1 Flash 1214 Q2_K_S](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1214-GGUF), six files totalling 298,014,272,672 bytes. The serving process had one MTT S4000 with 48 GiB VRAM, a 100 GiB host limit and MUSA 5.2 targeting mp_22. The comparison also needs the same tokenizer and template, the same DSpark companion if used, verified cache counts and the same generated work. A working engine for a different checkpoint is a separate experiment.

## Magnitude on this machine

We asked the installed Magnitude 0.3.32 service to inspect the existing local folder. It recognized the six files as DeepSeek V4.1 Flash 1214 Q2_K_S and reported the deepseek41 architecture. The service completed its memory assessment. We removed the temporary folder registration and checked that the prior list of locations was restored. The weights stayed in place. An initial attempt to start an isolated owner detected the existing service and did not take ownership.

| Check | Observed here | Interpretation |
|---|---|---|
| Vulkan version | 1.3.225 | Meeting the version requirement alone does not establish eligibility. |
| Compute timestamps | 0 valid bits | The installed runtime excluded the GPU for this reason. |
| Compute workgroup shared memory | 16,384 bytes | The newer published floor is 32 KiB. |
| Other Vulkan features | No buffer int64 atomics, no explicit workgroup memory layout or EXT memory budget reported | Additional compatibility gaps in this driver. |
| CPU assessment | 191,131,262,677 bytes required versus 107,374,182,400 available by the host limit | The reported deficit is 78.00 GiB. This value comes from the planner. We did not allocate that much RAM. |
| Model inference | No run | No Magnitude tokens/s result on this setup. |

[Host assessment](../measurements/residency/engine/magnitude.json) · [Read-only probe](../scripts/magnitude_preflight.py) · [Magnitude Vulkan requirements](https://github.com/magnitudedev/magnitude/blob/60f1ffe3ef4535039a346dae6ed754c601c3d484/inference/docs/compatibility.md#vulkan)

We checked the [0.3.35 release notes](https://github.com/magnitudedev/magnitude/releases/tag/%40magnitudedev%2Fcli%400.3.35) and the [compatibility document at that tag](https://raw.githubusercontent.com/magnitudedev/magnitude/%40magnitudedev%2Fcli%400.3.35/inference/docs/compatibility.md). The timestamp and shared-memory requirements remain. We did not install 0.3.35. The memory result belongs to 0.3.32. Its assessment records a selected context of 1,048,576 and a shortfall context field of 32,768. We have no separate timed smaller-context run. No conclusion about every MTT card or a future driver follows from this probe.

To repeat on an already indexed installation, expose just the intended Vulkan device, wait for the local model assessment, then run `python3 scripts/magnitude_preflight.py --out magnitude-check.json`. The script reads hardware information, the existing catalog and Vulkan device capabilities. It does not load a model. The published file adds the outcome of the temporary registration cleanup.

## Other paths

| Engine | Evidence | Remaining requirement |
|---|---|---|
| Patched llama.cpp using MUSA | [End-to-end measurements](residency.md) with these six files and the two-proposal live service | Maintain the pinned source, compiler, custom CPU and device libraries. |
| ik_llama.cpp | The earlier [CPU adapter and replay](agent-engines.md) loaded the model and fixed the template. Both measured replies changed. | Establish comparable outputs or add an independent task-quality evaluation before ranking speed. |
| Strata | The [current DeepSeek page](https://github.com/Niko1221/Strata/blob/main/docs/DEEPSEEK41.md) identifies 0.2.13 as the last version to launch V4.1 Flash. Its [older guide](https://github.com/Niko1221/Strata/blob/v0.2.13/docs/DEEPSEEK41.md) describes the 1017 packs. | A supported 1214 Q2_K_S route on this card has not been verified. |
| vLLM-MUSA | The [Moore Threads repository](https://github.com/MooreThreads/vllm-musa) points to a DeepSeek V4 Flash recipe on S5000. The earlier [loader audit](agent-engines.md) looked at GGUF handling. | Verify the S4000 kernel target, 1214 layout, GGUF support and offload memory budget together. |
| SGLang-MUSA | The [MUSA setup](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/mthreads_gpu.mdx) shows mp_31. The [V4.1 cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx) covers several other backends. | Neither reference establishes this mp_22, GGUF and memory combination. |
| KTransformers with SGLang | Its [heterogeneous V4 Flash example](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepSeek-V4-Flash.md) uses CUDA, MXFP4, a 5090 and at least 200 GB host RAM. | Recheck model, backend and host requirements before allocating hardware. |
| DeepInfer | The [upstream project](https://github.com/deepseek-ai/DeepInfer) describes SM100 and Ascend 950. | A MUSA build for the current GGUF is unverified. |
| TensorSharp2 | The [V4.1 model notes](https://github.com/SciSharp/TensorSharp2/blob/main/docs/models/deepseek41.md) describe an execution graph based on ggml_cuda. | Validate the exact model and a usable backend on this hardware before service testing. |

These are evidence levels. Only the patched llama.cpp result here is a measured S4000 performance result for the current experiment. The other rows describe previous replays or documentation checks, with no invented performance estimates.

## What transfers to this experiment

Separating expert placement from KV ownership was useful. The same checkpoint produced very different warm coding rates after different initial requests. We tested the cost of refreshing historical index keys, keeping a branch resident, and forecasting next-layer expert use from existing routes. The [measurements and limitations](residency.md) distinguish operator timing, complete client replies and offline predictions. No other engine's benchmark numbers were used as a substitute for this model and device.
