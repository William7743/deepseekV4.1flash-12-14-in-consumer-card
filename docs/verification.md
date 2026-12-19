# Faster target verification on a single S4000

**One configuration cleared 31 tokens/s on two of six unseen coding requests.** It delivered Python at 31.31 and Rust at 31.33 after a 132K conversation. Across all six tasks, its median was **30.29 tokens/s**, up from 24.00 on the installed profile. It still missed the per-request target, and long-context decode was slightly lower overall. I left the installed configuration unchanged.

[中文记录](zh.md) · [Host and MUSA code](../experiments/verification/README.md) · [Transfer variants](../experiments/verify-waits/README.md) · [Audited results](../analysis/verification_cost.py)

![Six paired first coding streams on the S4000. The same optimized settings cleared 31 on two tasks.](verification.png)

## What the user experienced

The optimized settings in the chart were the candidate in trial one and the matched control in trial two. The second binary added disabled transfer and polling options. This pooled view describes the same active settings across both builds. Each new question was served once per profile, with no prompt-cache reuse. No per-question choice of the faster profile was made.

| Client measure | Installed | Optimized |
|---|---:|---:|
| Median decode, tokens/s | 24.00 | **30.29** |
| Median of mean token intervals | 41.67 ms | **33.02 ms** |
| P95 of 762 adjacent text gaps | 194.68 ms | **170.17 ms** |
| Median time to first text | **3.001 s** | 3.380 s |
| Median time to finish the complete response | 8.524 s | **8.460 s** |
| Long decode, median of twelve replies, tokens/s | **14.758** | 14.725 |
| Restore and finish both long replies, median of six returns | 11.232 s | **11.091 s** |

The 26.18% gain relative to the installed profile includes previous cache, draft and compute changes. The isolated improvement from the new verification path was 3.57% on trial one's three tasks. Streamed output got faster, but the first text took about 380 ms longer than on the installed profile. Speculative output still arrives in bursts.

## Trial 1. Spend less time verifying each draft

Three changes ran together. CPU workers reused the packed activation across expert tiles. The leader made mapped GPU results available directly to the ordered expert reduction, keeping the buffer locked through its last read. Finally, the graph grouped small operations and avoided a redundant barrier and repeated expert scans. The accelerator still computed exactly the selected experts. The model, quantization, draft cap and token verification rules stayed fixed.

| Unseen problem | Input tokens | Installed | Matched control | Optimized | Passes, control → optimized |
|---|---:|---:|---:|---:|---:|
| Python · dictionary updates | 67 | 24.38 | 29.22 | **30.31** | 27 → 27 |
| Rust · digit validation | 69 | 25.42 | 30.22 | **30.27** | 26 → 26 |
| Go · HTTP status classes | 78 | 22.07 | 25.32 | **26.25** | 32 → 32 |

All three speed columns use tokens/s. The matched arms used identical libraries with the new switches off and on. They accepted 296 proposals apiece, with 85 target passes for 381 output intervals. Median speed rose from 29.22 to 30.27. Mean verification time fell from 135.99 to 132.07 ms per block. The client saved 156 ms of streaming on Python, 7 ms on Rust and 178 ms on Go. Pooled P95 gap increased slightly, from 167.26 to 167.81 ms.

### Where the gain appeared

The instrumented leader recorded 3,094 barriers during a six-position target graph in the matched control and 2,362 with the changes. Across all 85 passes, mean target graph time fell from 131.17 to 127.47 ms. The routed stage fell from 59.62 to 57.16 ms. These timings exclude the separate draft model. The verification phase also includes work outside the target graph.

For a closer comparison, I aligned passes at the same output offset and required the same width, number accepted, CPU group count, singleton count and routed CPU row count. **79 of 85 passes matched.** These filters do not establish identical cache history. The following figures apply to that subset only. Selection of the subset did not affect the headline rates.

![Observed changes to the graph leader's time across 79 matched target passes.](verification-cost.png)

The collection span shortened in **76 of 79** matches. It includes stream synchronization, collecting a shared projection and related bookkeeping. The leader's tile-processing span rose from 38.96 to 39.47 ms in this subset. The evidence supports less time collecting results and coordinating workers. It cannot attribute the full gain to a faster arithmetic kernel. The leader can wait inside routed work, so those figures overlap.

The [separate numerical run](../measurements/verification/audit76a/events.txt) verified 460,985,856 device output values against the original route kernels and checked CPU expert tiles against the previous vector implementation. A device pairing variant ran 27.90 on familiar Go and 33.63 on familiar Rust, versus 27.36 and 33.78 on the simpler path. Pairing did not clear the preset advantage required for selection.

[Trial 1 schedule and counters](../measurements/verification/README.md) · [Recompute passes](../analysis/verification.py)

## Trial 2. Is the extra fifth-position veto still useful?

Both experimental arms kept the new verification path, the expanded weight cache and the cost-based DSpark scheduler. The matched control kept the [additional Rattle hurdle](rattle.md). The candidate removed it. The target still verified every proposal. I also tested returning GPU rows with one contiguous copy and checking for completed reads while other tiles were ready. The simpler mapped-store variant without extra polling won calibration. Those two alternative changes were disabled for all fresh cases.

| Unseen problem | Input tokens | Installed | Veto on | Veto off | Passes with either setting |
|---|---:|---:|---:|---:|---:|
| Python · split an amount | 72 | 23.62 | **31.31** | 30.95 | 24 |
| Rust · Roman numerals | 69 | 24.74 | **31.33** | **31.06** | 24 |
| Go · timetable lookup | 72 | 21.57 | 27.86 | 27.71 | 31 |

Removing the veto lowered median decode by 1.16%, from 31.31 to 30.95 tokens/s. The unrounded Python rate was 30.9475, below the target. Each arm accepted 302 proposals. The no-veto version submitted nine more proposals, with no change in target pass count. The direction of the difference reversed relative to the [earlier three-question study](rattle.md). Neither threshold is a universal winner.

The Python case ran once more with detailed graph clocks disabled. The identical answer streamed at 31.05 tokens/s. This was a **repeat**, excluded from the fresh measurements. The earlier familiar Rust pilot at 33.78 tokens/s is also excluded.

[Trial 2 timing and input correction](../measurements/verify-waits/README.md) · [Recompute the decision](../analysis/verify_waits.py)

## Returning to the long conversation

| Trial and role | Long decode, tokens/s ↑ | Restore through two completed replies, s ↓ |
|---|---:|---:|
| 1 · installed | 14.740 | 11.215 |
| 1 · matched control | 14.734 | **11.084** |
| 1 · optimized host | **14.766** | 11.085 |
| 2 · installed | **14.758** | 11.255 |
| 2 · optimized host, veto on | 14.716 | **11.092** |
| 2 · optimized host, veto off | 14.745 | 11.101 |

Each cell is a median of six long replies or three complete returns. Trial one's optimized version recovered 1.83 ms more slowly than its matched control. In trial two the veto-on version returned 163 ms faster than installed, with 0.28% lower long decode. The strict rule allows no loss on either measure against either control. Small differences from a single observation per case are insufficient to establish a repeatable regression or equivalence. Both trials missed the full rule.

## What still limits 31 tokens/s

A 128-token response allows 4,096.77 ms from first to last text. The timetable request illustrates why improving one pass is only half of the problem. The veto-on version averaged **147.06 ms per pass**, faster than either qualifying request. It needed **31 passes**, compared with 24 for each qualifying request. That put it 462 ms over budget. At the same pass count, average cost would need to drop to 132.15 ms. At unchanged cost the answer would need to finish in at most 27 passes, four fewer. These are separate estimates. Changing draft width changes both quantities.

The next useful test is to target early mismatches on low-acceptance requests while keeping the current ordered reduction and memory path fixed. On both Go problems, the tested arms saved no target passes. Lowering the extra veto alone did not recover enough accepted positions. The linked [cost analysis](../analysis/verification_cost.py) distinguishes pass-count changes from changes in time per pass.

## Reproduction and limits

One 48 GiB MTT S4000, 100 GiB host memory limit, 15-core CPU quota, DeepSeek V4.1 Flash 1214 Q2_K_S and DSpark. Each paired process restored the same 132,270-token snapshot twice for warm-up, with two long replies per restore. Its first new coding prompt then generated 128 tokens greedily with seed 42 and zero cached prompt tokens. A final restore and two more continuations immediately followed. Each long request contained 132,227 tokens. The operating system page cache was retained. Rate uses 127 intervals between the 128 nonempty text events, and total output is independently checked against the server token count.

All 18 measured coding replies matched the corresponding text digest and usage on each question. The surrounding long replies also matched. The tests did not execute the generated programs, establish general answer equivalence, or exercise a million-token prefill. All 27 test processes exited cleanly, including the diagnostic repeat. The target and draft restored together 81 times. The original 457,320,868-byte snapshot matched the archived copy. The two measured budgets covered 14 min 05 s and 14 min 31 s. These totals exclude engineering between runs and do not represent total instance charges.

For the second trial, the original exporter read the previous input file's modification time. The original export is preserved. A separate [digest and timestamp record](../measurements/verify-waits/transfer77.json) confirms that the correct input file arrived after selection and before the first new server period.

Run `python analysis/verification_cost.py` from the repository root to reproduce the six-task view, pass alignment, timing breakdown and budget estimates without a GPU. Use the [trial procedure](../measurements/verification/README.md#client-procedure) and your own compatible history for a new hardware study. The published questions are now known and should be replaced for additional first-exposure claims.
