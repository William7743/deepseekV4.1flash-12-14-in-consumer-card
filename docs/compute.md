# Can the first coding reply after 132K reach 31 tokens/s?

**Yes on one of three new questions.** On a single MTT S4000, the optimized build decoded Python at **33.37 tokens/s**, Rust at **29.98** and Go at **26.92**. All three replies finished sooner than on both controls. The long-context check narrowly missed the release threshold. The installed profile remains unchanged.

[Build and run](../experiments/compute/README.md) · [Frozen plan](../measurements/compute/frozen70.json) · [Timing evidence](../measurements/compute/README.md) · [Recompute](../analysis/compute.py) · [中文记录](zh.md)

![Three matched controls and optimized first replies, including end-to-end time and a line at 31 tokens per second](compute.png)

## First-exposure results

Each point is the first coding question in a new server process, immediately after two pairs of long continuations. The user has a single active request. The service sent 128 output tokens over 128 nonempty text events, with zero coding prompt tokens reused. After coding, we restored the original 132,270-token session and immediately ran two long continuations. Each long input was 132,227 tokens. All nine timed periods used identical model and draft files.

| Question | Input tokens | Installed, tok/s | Matched control, tok/s | Optimized, tok/s | Mean ITL, ms | Full reply, control → optimized |
|---|---:|---:|---:|---:|---:|---:|
| Python · parse one CSV record | 64 | 27.33 | 32.72 | **33.37** | 29.97 | 7.38 → 6.93 s |
| Rust · decode percent escapes | 69 | 26.50 | 29.59 | **29.98** | 33.35 | 7.56 → 7.38 s |
| Go · bounded retry delay | 68 | 23.52 | 26.11 | **26.92** | 37.15 | 8.24 → 8.10 s |

The comparison with the **matched control** isolates this set of compute changes. It used the same binaries, candidate graph, adaptive draft policy, token counts and answers. Median speed rose **1.31%**, from 29.59 to 29.98 tokens/s. The individual increases were 2.00%, 1.31% and 3.10%.

The **installed profile** comparison includes previous changes to placement, asynchronous I/O, CPU arithmetic, graph scheduling and speculation. Its four-proposal limit differs from the candidate's adaptive cap of five. Median speed improved **13.15%** over that profile. For Python alone the installed profile accepted 100 of 105 proposals. Both other builds accepted 104 of 105. That reduced the number of passes from 27 to 23. The matched control was already above 31 on Python.

All three versions returned identical text hashes for every new question, its warm-ups and both subsequent long replies. The matched versions also agreed on draft and acceptance counts. We did not execute the generated programs or grade correctness. The 128-token cap can end a response partway through a program.

## What the changes did

| Change | Observable evidence | Limitation |
|---|---|---|
| Keep resident expert data on the GPU through gate, up, clamped activation, Q8_K packing and down | [Python](../measurements/compute/k1xnew/events.txt), [Rust](../measurements/compute/k2xnew/events.txt) and [Go](../measurements/compute/k3xnew/events.txt) logged 69,381 routed rows across 3,240 eligible calls with zero fallback. | The calls include eligible short prompt tails. We did not measure PCIe bandwidth. |
| Let the shared Q8 down projection run concurrently with routed work | The last periodic samples showed at least 750, 1,000 and 1,000 submissions respectively, each with a matched join. | The joining cost and degree of device overlap were not separately timed. |
| Vectorize the host activation and use larger CPU tiles when four or more groups are active | At the same logged call counts, total CPU work items fell from 1,999,872 to 1,027,440. The reference and vector test agreed on 4,718,592 inputs. | These are periodic counter samples. Reducing the job count does not reduce the model's arithmetic by that percentage. |

The [GPU implementation](../experiments/compute/device70.cuh) checks all three resident slots and the original expert choices. The [packing kernel](../experiments/compute/pack70.cuh) preserves the sign and first index of an equal-magnitude maximum. The [host implementation](../experiments/compute/vector70.h) and device implementation use the same coefficients from [Arm's exponential approximation](https://github.com/ARM-software/optimized-routines/blob/master/math/exp2f_data.c). Implementation notes and the numerical test commands are in the [build guide](../experiments/compute/README.md).

### How much did keeping the work on the GPU add?

The familiar development prompt ran at 31.690 tokens/s with the switches off, 32.594 with dense, vector and tile changes, and 32.596 with all changes. The difference between the last two is too small to credit the GPU-only portion with a speedup. The [selection rule](../measurements/compute/frozen70.json) preferred the full build unless the alternative was over 1.5% faster. Selection happened before sending the [three new questions](../scripts/fresh_compute_cases.py). The development prompt is excluded from the headline results.

The [verification process](../measurements/compute/proof70a/events.txt) checked all 21,760 fused rows against host packing. That covers 57,185,280 packed bytes. Its periodic counters also verify at least 127,180,800 routed FP32 values, 21,196,800 reduced outputs, 21,196,800 shared projection values and 27,238,400 attention projection values. The extra work was disabled in every timed process. The [standalone tests](../measurements/compute/guard70.json) found no differences on 2,097,152 scalar gates and 21,528 GPU quantization blocks. The checked samples do not prove bitwise equality for all floating-point inputs, math libraries or compiler flags.

## Did the long conversation stay as fast?

| Metric | Installed | Matched control | Optimized |
|---|---:|---:|---:|
| First coding decode, median tok/s | 26.50 | 29.59 | **29.98** |
| Coding mean ITL, median ms | 37.74 | 33.79 | **33.35** |
| Coding first text, median s | 2.889 | 2.984 | **2.746** |
| Coding P95 gap, 381 pooled intervals, ms | 182.80 | 172.23 | **170.33** |
| Full coding reply, median s | 8.008 | 7.561 | **7.378** |
| Long decode, median of six replies, tok/s | **14.678** | 14.643 | 14.628 |
| Long gap, pooled P95, ms | **149.51** | 150.02 | 149.76 |
| Restore through second long reply, median of three returns, s | 11.2152 | **11.2009** | 11.2155 |

The deployment rule requires no decline in median long decode and no increase in the time through both replies. Relative to the installed profile the measured long decode was **0.34% lower** and the median return took **0.28 ms longer**. The difference is small enough that a single run per question cannot distinguish it from noise. The strict rule still fails. This study reused one long conversation. It cannot establish performance on independent long histories, a full AgentX replay or a million-token prefill.

## Why Go missed despite the fastest verification passes

The time available for 127 token intervals at 31 tokens/s is **4.097 seconds**. Each verification contributes one output plus any accepted draft tokens. We reconciled the logged pass count against 127 minus accepted proposals. Pass time includes draft work and client-visible delivery.

| Optimized question | Accepted / proposed | Passes | Mean ms per pass | Budget at current acceptance | Maximum passes at current cost |
|---|---:|---:|---:|---:|---:|
| Python | 104 / 105 | 23 | 165.47 | 178.12 ms | 24 |
| Rust | 101 / 109 | 26 | 162.91 | 157.57 ms | 25 |
| Go | 96 / 121 | 31 | 152.18 | 132.15 ms | 26 |

Go had the **lowest cost per pass** and needed the **most passes**. At fixed acceptance Rust needs 5.34 ms less per pass and Go needs 20.03 ms less. At fixed pass cost the corresponding reductions would be one and five passes. These are conditional budgets. Wider speculation can raise pass cost and change acceptance.

The next useful comparison would measure acceptance and cost together on a fresh set of harder questions. Retain the current launch configuration until repeated, paired long-context checks pass.

The [cleanup record](../measurements/compute/guard70.json) covers 13 processes and 39 target and draft restores. The integrated build through final server exit took **782 seconds**. The original server was stopped beforehand, the temporary endpoint was closed afterward, and the saved snapshot matched all 457,320,868 bytes.
