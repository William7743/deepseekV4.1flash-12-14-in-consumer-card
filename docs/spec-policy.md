# Which draft tokens are worth verifying?

**One of three fresh replies exceeded 31 tokens/s.** On a single MTT S4000 the new DSpark policy delivered Python at 26.59, Rust at 30.40 and Go at 32.33 tokens/s. Median decode rose 3.49% over the previous policy on these same questions, driven by Rust. The previous policy decoded Python and Go faster. The new policy stays experimental.

[Implementation](../experiments/spec-policy/README.md) · [Timing records](../measurements/spec-policy/README.md) · [Recompute the results](../analysis/spec_policy.py) · [中文记录](zh.md)

![Decode speed and verification pass counts for each of three new questions](spec-policy.png)

## What changed

The [previous policy](compute.md) used the request's cumulative acceptance to decide whether to construct a fifth proposal. It could then discard that proposal if joint confidence was below 78%. On the previous Go question, early rejections led to long stretches of four-token drafts. Rejections of a five-token prefix could also force one correction-only pass.

The [new controller](../experiments/spec-policy/policy73.h) computes the five-position draft when room permits. It estimates how many tokens the target can deliver for each prefix, using both current confidence and decaying acceptance history. It divides that estimate by a regularized cost for verifying three, four or five proposals. It can draft again immediately after a rejected suffix. The target model still verifies every proposed token.

A separate [greedy selection shortcut](../experiments/spec-policy/verify73.h) finds a unique allowed maximum without constructing and sorting the full candidate list for eligible target decisions. Ambiguous or unsupported cases stay on the original sampler. The draft backend supplied preselected candidates and consistently used its original path.

## First request after a long conversation

DeepSeek V4.1 Flash 1214 Q2_K_S and the same DSpark model ran on a single 48 GiB S4000. Every version and question started a fresh process. The client restored a 132,270-token history for two pairs of continuations before sending one new question. Each coding reply used zero cached prompt tokens and generated 128 tokens. The client immediately restored the history again and measured both long replies. All nine coding responses matched their respective controls' text hashes. We did not run the generated code or grade functional correctness.

| Fresh question | Inputs | Installed tok/s | Previous tok/s | New tok/s | New mean ITL | Full reply, previous → new |
|---|---:|---:|---:|---:|---:|---:|
| Python · stock adjustments | 69 | 22.94 | **27.02** | 26.59 | 37.61 ms | 7.848 → 8.264 s |
| Rust · byte padding | 63 | 25.13 | 29.38 | **30.40** | 32.89 ms | 7.489 → 7.242 s |
| Go · count names from a reader | 68 | 26.82 | **32.58** | 32.33 | 30.93 ms | 7.273 → 7.139 s |

The previous and new policies used identical binaries and compute settings. This contrast includes the greedy selection change, the width rule and immediate redrafting. It cannot attribute the complete result to any one of them. The installed reference also differs in earlier compute optimizations and draft cap. Its rate is context for the entire stack.

Median complete reply time fell from 7.489 to 7.242 s. The **sum** across all three increased from 22.610 to 22.645 s because Python's extra 416 ms outweighed Rust and Go's savings. Go started delivering text 161 ms earlier, which explains why it finished earlier despite lower decode speed. Each cell is one observation.

## Did acceptance improve?

More tokens were accepted, but the fraction of proposals accepted fell. One target pass emits one token plus the accepted proposals, unless the response ends. The records confirm that these 381 post-first-token intervals are exactly the number of passes plus accepted draft tokens in each comparison.

| Measure across three new replies | Previous | New |
|---|---:|---:|
| Proposed tokens | 339 | 351 |
| Accepted draft tokens | 303 | 305 |
| Pooled acceptance fraction | **89.38%** | 86.89% |
| Target passes | 78 | **76** |
| Output tokens per pass after first text | 4.88 | **5.01** |
| Draft positions computed but never issued | 38 | **17** |
| Greedy target selection, cumulative | 117.441 ms | **25.092 ms** |
| Mean verification phase per speculative block | **142.43 ms** | 146.12 ms |
| Cumulative verification phase | 10,967.23 ms | 10,959.31 ms |

The target selection measurements cover 380 choices per arm. One final token in the Rust reply used an ordinary step outside speculative verification. Selection time is included in the verification phase. Adding them would double-count it. The new policy cut 92.35 ms from logged target selection while total verification time fell only 7.92 ms. Other verification work absorbed much of that gain. We did not isolate kernel time. Neither timed policy used a correction-only step here.

| Question | Accepted / proposed, previous → new | Passes | Measured ms/pass, new | Budget for 31 at that pass count |
|---|---|---:|---:|---:|
| Python | 99/120 → 99/131 | 28 → 28 | 170.59 | 146.31 |
| Rust | 100/113 → 102/112 | 27 → 25 | 167.10 | 163.87 |
| Go | 104/106 → 104/108 | 23 → 23 | 170.79 | 178.12 |

A 128-token reply can spend 127 ÷ 31 = 4.097 seconds between first and last text. Rust missed by about 81 ms and Python by 680 ms. **Only Rust avoided passes.** On Python, eleven extra proposals yielded zero additional accepted tokens. The elapsed time per pass includes draft construction, target work and delivery.

## Returning to 132K

| Client measurement | Installed | Previous | New |
|---|---:|---:|---:|
| Median coding speed, tokens/s | 25.13 | 29.38 | **30.40** |
| Median coding mean interval, ms | 39.79 | 34.04 | **32.89** |
| Pooled P95 coding gap, ms | 187.94 | **174.70** | 175.69 |
| Median coding first text, s | **2.723** | 2.767 | 2.813 |
| Long decode, median of six replies, tokens/s | 14.511 | 14.522 | **14.562** |
| Time to restore and finish both replies, median of three returns, s | 11.232 | **11.200** | 11.224 |

Both long measurements held or improved against the installed service. Against the previous compute build, long decode rose 0.28% while complete return time increased by 23.82 ms. The deployment rule required no loss on either metric against both controls and 31 tokens/s on each new question. This small sample cannot separate ordinary variation from a persistent slowdown. Keep the current configuration until the criteria are satisfied.

## Could a stricter fifth-token decision help?

The old controller verified five proposals 33 times and accepted all five on all 33 occasions. The new one tried 62 times and accepted all five on 50 occasions. These events occur at different positions, so the extra attempts cannot be compared one for one.

The [offline sensitivity check](../analysis/fifth_position.py) uses only values recorded before each verification to flag decisions. Write p4 and p5 for the logged raw probabilities of reaching the fourth and fifth positions, and c for the fractional price of widening from four to five. Under the confidence model, the expected progress for four proposals lies between **1 + 4p4** and **4 + p4**. That bounds the fifth-position hurdle between c times those quantities. The experiment's controller also uses history, which can override the raw signal.

A conservative screen comparing p5 with the upper hurdle flagged five Python attempts, one Rust attempt and no Go attempts. All six fell short of the fifth token. The same screen would have dropped **two successful fifth tokens** on the earlier development Go prompt. These are post-test classifications on a fixed log. Shorter blocks can change future drafts, token boundaries and costs. No speed gain is claimed from this screen.

## Controls and scope

The [development screen](../measurements/spec-policy/selection73.json) used the previous Go and Rust prompts, in that order, with a long restore between them. The smaller of the two relative speed ratios was 1.0079 for the cost policy and 1.0054 for full-width proposals. The [rule and fresh questions](../measurements/spec-policy/frozen73.json) were locked before exposure. The familiar Rust development result of 32.55 is excluded from the fresh results.

The S4000 verification process checked 254 accelerated target choices against the ordinary sampler. Separately, 150 synthetic CPU streams checked token and text equality, including fallback across a 4,110-token input. Linux ran 12,006 checks covering prefix bookkeeping, output budgets and maximum selection. The [final record](../measurements/spec-policy/guard73.json) confirms 39 successful target and draft restores, the unchanged 457,320,868-byte session and no remaining trial process. The integrated build through the last server exit took 790 seconds. The study uses a restored long history and a single streaming client. It does not establish performance for full-window prefill or the entire AgentX corpus.
