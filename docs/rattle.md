# Rattle and the first coding request after 132K tokens

**The fastest new cache result was 30.23 tokens/s.** The expanded expert cache sped up streaming on three new problems and met the long-context checks. It delayed first text and completion of every coding request. I kept the installed configuration unchanged.

![First-request decode on three different questions per experiment. The Rattle gate lowered median speed 1.56 percent. Preparing the expanded host cache raised it 1.36 percent.](rattle.png)

Each panel compares a single change against a matched control. The panels use different questions. The target is at least 31 tokens/s on **each** first coding request, identical text and usage, and no decline in either long-context measure against both the installed and matched controls. No candidate passed the complete test.

[中文报告](zh.md) · [Rattle source](../experiments/rattle-policy/policy/src/main.rt) · [Cache implementation](../experiments/rattle-reserve/README.md) · [Test protocol](#protocol-and-limits)

## 1. Should the target verify the fifth draft?

The previous DSpark scheduler trades expected progress for the estimated price of another position. A strong recent history can mask a weak current fifth proposal. I used [Rattle](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) to generate a conservative threshold table. The server looked up the threshold while deciding how many proposals to verify. All accepted tokens still came through target verification.

At a 10% incremental cost with 90% joint confidence through the fourth proposal, the new rule requires at least 49% joint confidence through the fifth. Rattle calculated the table before the run. Neither the compiler nor the proof checker ran inside the serving loop. See the [derivation and implementation](../experiments/rattle-policy/README.md).

| Fresh problem | Input | Installed tok/s | Gate off | Gate on | Mean ITL with gate | Passes, off → on |
|---|---:|---:|---:|---:|---:|---:|
| Python · group adjacent dates | 68 | 23.53 | 29.36 | 29.38 | 34.03 ms | 23 → 23 |
| Rust · checked polynomial | 63 | 25.33 | 29.85 | 26.58 | 37.62 ms | 24 → 25 |
| Go · stable partition | 67 | 24.85 | 30.53 | 29.74 | 33.63 ms | 24 → 25 |

**The gate lost two accepted proposals across the three requests.** It shortened 8 of 61 five-position decisions. In four of those eight cases the target already disagreed before the shortened prefix ended. In the other four it accepted the whole shortened prefix. We cannot know whether the next proposal would have matched from those logs alone. Changing the end of one block changes the next draft and its price estimate.

An independent [position-by-position audit](../analysis/rattle_diagnostic.py) found five starts where the control submitted five, the candidate submitted four, and both logged the same rounded fourth and fifth scores. At Rust offsets 28 and 57 and Go offset 57 the control accepted all five. The two Python controls rejected part of the block. The other three cuts lack a comparable five-position control. Offsets count output intervals after first text. Equal rounded scores and text digests do not establish identical internal states.

| Measured across three replies | Gate off | Gate on |
|---|---:|---:|
| Accepted / submitted proposals | 310 / 337 | 308 / 336 |
| Verification passes | 71 | 73 |
| Progress per pass, tokens | 5.37 | 5.22 |
| Mean verification phase per block | 153.89 ms | 156.85 ms |
| Total time for verification phases | 10.926 s | 11.450 s |
| Median time to first text | 2.938 s | 3.317 s |
| Pooled P95 text gap | 189.16 ms | 195.59 ms |
| Median time to finish the HTTP body | 7.500 s | 7.985 s |

Median decode fell **1.56%**, from 29.85 to 29.38 tokens/s. Compared with the installed profile the full candidate stack still gained 18.23%, including several earlier changes. The matched comparison isolates the new gate. The Rust control ran later and its surrounding long requests were also faster. One observation per configuration cannot isolate all host variation.

**The return to 132K also missed the release rule.** Median long decode was 14.176 tokens/s installed, 13.966 with the gate off and 14.057 with it on. Median time from restore through the end of both replies was 11.383, 11.442 and 11.668 seconds respectively.

**What was checked.** The [Rattle executable](../measurements/rattle-policy/compiler/compiler74.json) produced the same table twice. Every byte passed an independent ceiling check. [AnTT](../experiments/rattle-policy/guard/src/Lib.antt) checked six arithmetic statements and rejected an off-by-one mutation. Stage 0 requires `--unproved`, so the application has no end-to-end proof. The native boundary test covered 924,242 decisions. The 120 synthetic streams matched text and token IDs. A separate S4000 calibration matched the reference sampler on 254 accelerated decisions.

[Gate measurements](../measurements/rattle-policy/README.md) · [Recompute the first trial](../analysis/rattle_policy.py)

## 2. Can the host retain each cold expert weight for the entire request?

**All three fresh requests streamed faster. All three HTTP responses took longer.** The expanded pool removed 1,780 recorded repeat reads of routed expert projections. It raised median decode from 28.58 to 28.96 tokens/s (+1.36%). The fastest response reached 30.23 tokens/s. None met 31.

The second experiment kept the Rattle gate active on both arms. The [cache patch](../experiments/rattle-reserve/README.md) increases the host pool's ceiling from 1,536 to 6,144 projection buffers when cgroup headroom permits. A cursor takes unused slots directly. One worker asks Linux to prepare 2,560 extra anonymous buffers, about 9.24 GiB, while the main thread works. The worker does not read or predict expert weights. The actual routing decision still determines each load. Each request used 3,401 to 3,813 distinct slots. GPU expert capacity and KV settings were unchanged.

| Fresh problem | Input | Installed tok/s | Standard pool | Expanded + prepared | Candidate mean ITL | Target passes |
|---|---:|---:|---:|---:|---:|---:|
| Python · order dependent tasks | 62 | 22.81 | 27.17 | **28.85** | 34.66 ms | 28 → 28 |
| Rust · subtract intervals | 67 | 22.28 | 28.58 | **28.96** | 34.52 ms | 27 → 27 |
| Go · reassign released IDs | 66 | 25.12 | 28.86 | **30.23** | 33.08 ms | 27 → 27 |

The two arms delivered the same 299 accepted proposals and executed the same 82 target passes. Python used 27 speculative blocks and one ordinary step. The other answers used 27 speculative blocks each. The gain came from shorter passes. A separate familiar Rust calibration reached **32.53 tokens/s**. It was used for configuration selection and is excluded from these results.

### Where the time went

| Client measurement | Standard pool | Expanded + prepared |
|---|---:|---:|
| Server read bytes during decode, three requests | 26.529 GB | 19.982 GB |
| Direct projection reads during decode | 7,423 | 5,723 |
| Repeat projection reads over the coding turns | 1,780 | 0 |
| Average verification phase per speculative block | 141.32 ms | 135.58 ms |
| Median time to first text | 2.841 s | 3.391 s |
| Median of mean token intervals | 34.99 ms | 34.52 ms |
| Pooled P95 gap | 175.91 ms | 167.57 ms |
| Median time from last text to complete HTTP body | 400 ms | 917 ms |
| Median complete HTTP time | 7.734 s | 8.694 s |

The server's read counter fell 24.68%. It covers more than the direct cache and cannot identify physical SSD traffic alone. Host buffers eliminate repeat loads only within this request. Cold weights still need a first read.

| Candidate minus matched control | To first text | First to last text | Last text to HTTP completion | Full request |
|---|---:|---:|---:|---:|
| Python | +660 ms | −273 ms | +531 ms | +918 ms |
| Rust | +503 ms | −60 ms | +517 ms | +960 ms |
| Go | +491 ms | −200 ms | +508 ms | +800 ms |

The columns add before rounding. In all three runs the worker finished its page preparation. Releasing the larger arena took 837–870 ms in the server. This syscall sits inside request handling and cannot be added again to client time. The logs do not isolate how much of the extra delay came from preparation, memory contention or cleanup. A user sees faster streaming once text starts. A client that waits for the complete body waits longer.

### Long-context return

| Median after switching back | Installed | Standard pool | Expanded + prepared |
|---|---:|---:|---:|
| Long decode, six replies, tokens/s | 14.598 | 14.522 | **14.642** |
| Restore through completion of both replies, three returns | 11.332 s | 11.272 s | **11.215 s** |

The expanded pool passed both long-context comparisons in this sample. The observed difference from the same binary with the standard pool was 0.82% on long decode and 57 ms on the complete return. The return clock begins when the client requests restoration. It excludes the extra delay closing the previous coding response. These small differences do not rule out a regression under different host load.

[Cache records](../measurements/rattle-reserve/README.md) · [Recompute the second trial](../analysis/rattle_reserve.py)

## What still separates these answers from 31?

At 128 output tokens, the first-to-last interval may take **4,096.77 ms**. At the same number of target passes the measured streams need the following reductions.

| Fresh request | Measured ms/pass | Allowed ms/pass | Total gap | Time reduction needed |
|---|---:|---:|---:|---:|
| Python | 157.20 | 146.31 | 304.84 ms | 6.93% |
| Rust | 162.39 | 151.73 | 287.86 ms | 6.57% |
| Go | 155.60 | 151.73 | 104.35 ms | 2.48% |

The logged target and draft token selection together took 9.4–9.7 ms per reply. Even a hypothetical zero cost for **all** that selection would leave the fastest answer at 30.30 tokens/s. In the three expanded-cache replies, measured verification used 10.982 s and draft construction used 1.898 s. The next controlled experiment should keep the cache mechanism fixed, remove the fifth-position veto in a matched arm, and time routed CPU work, device waits and the mandatory verification path separately. The two panels used different prompts, so their gains cannot be combined arithmetically. Improving first-text time and amortizing cleanup would require a separate lifecycle test.

[Recompute alignment, phase costs and headroom](../analysis/rattle_diagnostic.py)

## Protocol and limits

One MTT S4000 with 48 GiB, 100 GiB cgroup memory limit and a 15-core CPU quota served DeepSeek V4.1 Flash 1214 Q2_K_S with its DSpark draft. One client issued one request at a time. Each question and configuration ran in a new loopback server. The client first restored the same 132,270-token history for two pairs of long continuations. It then asked a new coding question, restored the history again, and collected two more replies. Each long request contained 132,227 input tokens. The installed reference used its original earlier optimizations and a cap of four draft positions. Matched arms used a cap of five.

All 18 measured coding responses had zero prompt-cache hits, 128 output tokens and 128 nonempty text events. Within each question all three payload and output digests matched. So did the surrounding long answers. Rate is 127 divided by the seconds from first to last text. Mean interval is the inverse of that rate. The P95 pools all 381 gaps per arm. Speculation produces bursts, so the average interval does not describe the longest visible pauses.

The two trials took **28 min 37 s** from the first integrated build through final server exit, including a client restart between calibration and the second holdout. This excludes earlier CPU toolchain preparation. All 25 disposable servers exited, and 75 restores of the target and draft state completed. The original 457,320,868-byte snapshot matched its archived copy after each trial. The service was stopped before testing and remained stopped afterward. No experimental profile was deployed.

Each observation is a short stream on one shared host. The tests did not grade the generated programs, run a complete AgentX corpus or prefill a million tokens. The private long-session snapshot is excluded from publication. The [gate prompts](../scripts/fresh_rattle_cases.py), [cache prompts](../scripts/fresh_reserve_cases.py) and [client](../scripts/first_trials.py) support reproduction using a compatible history. Use new questions for future first-exposure claims.
