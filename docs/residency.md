# Why the same coding reply ran at 18 and 21 tokens/s

**A fixed four-proposal build generated the same Python answer at 21.46 tokens/s after warm-up.** The first request ran at 3.73 tokens/s and read 82.98 GB. The result belongs to one coding prompt on the MTT S4000. This study used the two-proposal guarded service as its baseline. The [later adaptive profile](adaptive.md) changes the proposal limit at request boundaries.

[Build and repeat the tests](../experiments/residency/README.md) · [Redacted measurements](../measurements/residency/) · [Offline verification](../analysis/residency_sweep.py) · [Engine compatibility](engine-compatibility.md)

## Start with the previous 19.28 result

The [earlier study](decode-proposals.md) used the same 55-token interval-merging prompt and 128-token reply with four DSpark proposals. It recorded 19.28 tokens/s across four replies. A later test after 132K traffic reported 17.24 on two replies. One of the two read 681 MB. We repeated the experiment to separate workload order, draft width, execution placement and kernel changes.

All six 1214 Q2_K_S files, the BF16-labelled DSpark companion, the 48 GiB S4000, the 100 GiB host limit, 14 CPU workers, one slot and the guarded prefill policy stayed fixed. We kept greedy decoding, the same prompt and answer hashes, zero prompt reuse and the corresponding historical draft counters. At two proposals the target accepted 76/101, at four it accepted 92/137. Each comparison below holds the proposal count constant.

### Two process starts, opposite orders

One fresh server started with two branches of a 132,227-token conversation, then switched to code. A second started with code and returned to the same long conversation. Each comparison uses four adjacent pairs, alternating which setting goes first. The process recorded zero storage reads in the paired requests. These are separate process starts on a shared machine. Other warm pages and scheduling can also vary.

| Coding test | Long conversation first | Coding first |
|---|---:|---:|
| 2 proposals, GPU target 54% → 67% | [16.90 → 16.93](../measurements/residency/long-first/two-check.jsonl) | [18.90 → 19.00](../measurements/residency/code-first/two-check.jsonl) |
| 4 proposals, 67%, original → wider MUSA Graph replay | [18.26 → 18.46](../measurements/residency/long-first/graph-check.jsonl) | [20.86 → 21.08](../measurements/residency/code-first/graph-check.jsonl) |
| Fraction of counted five-position gate assignments already eligible on the GPU | [30.76%](../measurements/residency/long-first/route-counts.csv) | [89.51%](../measurements/residency/code-first/route-counts.csv) |
| Fraction actually assigned to the GPU in those calls | 30.70% | 69.10% |

Rates are medians in tokens/s. **Raising a target cannot make absent experts resident.** The measured graph-only change added about 1.08% in each process. The larger difference was associated with the first workload. The 3,450-slot [expert bank](../tensor/experts.mu) normally admits on repeated use until full. An already filled bank can retain the previous task's experts even with zero physical storage reads during a later request. These counters cover five-position gate submissions with a nonempty GPU route list for the graph-only arm. They count position/expert assignments. They are neither VRAM utilization nor a direct measure of SSD misses.

The opposite order had a cost. For the 63-token long reply, control speed fell from 13.01 tokens/s when long came first to 11.80 after the coding series. One process per order cannot establish how much of the difference is caused by residency alone.

## What changed in the coding build?

Four draft proposals usually produce a five-position target verification. The prior graph path covered two and three positions. It also joined expert gate and up projections only when no more than 18 assignments were selected. In the new [device patch](../experiments/residency/coding-device.patch) the graph path covers widths 2–6. The joined operation allows up to 36 selected assignments and splits work into bounded launches. Both matrices must already be resident. No change was made to the model weights or the router's chosen experts.

- On the [projection test](../measurements/residency/kernels/dense.csv), the mean of the forward and reverse median times at width five went from 508.99 to 490.16 μs. These component times exclude the rest of the model.
- In the [joint four-pair test](../measurements/residency/code-first/joint-check.jsonl), generation rose from 20.64 to 21.31 tokens/s, with P95 content gaps of 186.4 and 175.5 ms. A background build overlapped one control trial. Omitting that whole pair gives 20.81 → 21.37. Both summaries are available in the JSON audit.
- A separate process used a fixed cap of four, the ordinary draft library and no mutable lab controls. It ran [four setup requests](../measurements/residency/fixed/code-prime.jsonl) and then [six measured requests](../measurements/residency/fixed/code.jsonl). All ten matched the historical input and output hashes, lengths and acceptance counts. The six measured rates ranged from 21.32 to 21.52 tokens/s, with zero process reads. Median interval was **46.59 ms**, P95 gap **174.07 ms**, TTFT **3.44 s** and complete request time **9.35 s**. This check establishes repeatability for that prompt. Compare paired arms above to estimate the effect of the code.
- On [two short prompts after switching](../measurements/residency/fixed/xy.jsonl), the first replies read 14.37 and 7.97 GB. Their speeds fell to 4.27 and 5.15 tokens/s. The last two replies per prompt reached 15.48 and 15.88 tokens/s. A wider draft is a workload-specific option.

For a 128-token reply with 92 accepted drafts, 127 output intervals took 35 target verifications. The fixed build's median interval corresponds to about 169 ms per cycle. At the same acceptance count, 70 tokens/s would require 51.84 ms per cycle. Additional kernel savings of a few percent cannot close that gap alone.

## KV management at two different levels

### 1. Score the index keys while validating the history

The main conversation KV stays in host memory. Four layers also keep device mirrors of FP16 index keys. Earlier code checked every row before scoring. The first overlap attempt launched a provisional score pass immediately and repaired changed regions. It was slower when the most recent keys changed, because it often launched the GPU twice.

The [revised path](../experiments/residency/overlap.cuh) checks the last 512 rows first. Other CPU workers compare the older rows while the GPU is scoring. Any stale ranges are corrected in complete tiles before the scores can be used. Heavy changes trigger a temporary return to the serial path. All rows remain subject to validation. Three standalone runs checked 328,442,772 FP32 values against a full-upload reference with zero bit differences. For 132,352 keys, three positions and a three-row tail edit, median operation time fell from 2.064 to 1.597 ms. An unchanged or fragmented history behaves differently.

| Input and output | Earlier interval → overlap, ms | Earlier speed → overlap, tokens/s | P95 gap, ms |
|---|---:|---:|---:|
| [Long first, 132,227 → 63](../measurements/residency/long-first/kv-pairs.jsonl) | 76.85 → 75.80 | 13.01 → 13.19 | 171.0 → 166.6 |
| Long first, 132,227 → 44 | 79.89 → 79.44 | 12.52 → 12.59 | 169.7 → 168.8 |
| [Code first, 132,227 → 63](../measurements/residency/code-first/kv-pairs.jsonl) | 84.72 → 84.06 | 11.80 → 11.90 | 187.7 → 185.2 |
| Code first, 132,227 → 44 | 86.15 → 85.08 | 11.61 → 11.75 | 185.1 → 180.7 |

All 16 adjacent comparisons favored overlap. The four median speed improvements range from **0.56% to 1.38%**. The 32 requests used 132,159 cached positions, matching replies and draft counters and zero measured storage reads. The operator-level percentage would overstate what the user experiences.

### 2. Decide when a snapshot is actually useful

The [branch trial](../measurements/residency/long-first/branches.jsonl) begins the timer before any explicit slot restore and ends it after the second response body. Each trial sent the same two requests in sequence. Four preparatory trials are retained separately from the eight scored trials. In all scored trials the server reported 132,223 cached positions, with four uncached positions per request. All answer and input hashes matched. No additional storage reads were charged to either the explicit restore or the requests.

| Session policy | Explicit restore | Wait to first text | Time through both replies |
|---|---:|---:|---:|
| Restore the saved slot before each pair | 1.246 s | 2.969 s | 13.895 s |
| Leave the active session in the server | 0 s | 2.033 s | 12.995 s |

For this repeated branch, retaining the session saved **0.94 s before first text** and **0.90 s through both replies**. The server's prompt cache was enabled in both arms. The test cannot identify which internal cache entry supplied each branch. The result applies to a known compatible resident session. Keep snapshots for recovery, eviction and switching tenants. Validate ownership and the exact prefix before reuse. The four-position study must stay separate from the preceding 68-position table.

## Can we prefetch experts early enough?

Before adding weight transfers, we [screened three predictors offline](../analysis/expert_predict.py) using existing X, Y and interval-merging route captures. For each held-out prompt, the other two provide initial statistics. Before scoring a layer, the conditional predictor can see the current preceding layer's expert IDs. It cannot see the target layer. We update only after the entire forward. Training lengths differ. No new weights were loaded for these estimates.

On the coding trace, four hints per layer from the adjacent-layer model achieved **62.86% precision** and **19.05% recall**. Simply favoring the previous forward's IDs with a popularity tie-break achieved **63.47%** and **19.24%**. When excluding experts seen in the last four forwards, the conditional model achieved **15.63% precision** and **11.66% recall** on the remaining decisions. This second diagnostic omits four initial forwards. Recent use is an imperfect proxy for residency. [Hint counts](../measurements/residency/expert-hints.csv) estimate wasted bytes only if every unused hint brought in three complete matrices. We have no measured prefetch speedup and left predictive transfers disabled.

## State left on the machine

After the trials the original two-proposal guarded profile was restored. The [eight verification replies](../measurements/residency/restored/recheck.jsonl) matched the earlier reference. The [final restore](../measurements/residency/restored/restore.json) reloaded 132,270 positions and four checkpoints. The fixed coding profile is an optional alternative. A successful code digest on this example cannot establish general answer quality. No million-token prompt or full AgentX corpus was tested here.

See [the measurement index](../measurements/residency/README.md) for the definitions and exclusions. Run `python3 analysis/residency_sweep.py --json` to inspect per-pair changes.
