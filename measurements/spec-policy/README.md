# DSpark policy measurement records

[Report](../../docs/spec-policy.md) · [Build instructions](../../experiments/spec-policy/README.md) · [Analysis](../../analysis/spec_policy.py)

One MTT S4000, DeepSeek V4.1 Flash 1214 Q2_K_S and the same DSpark draft throughout. The integrated build and all server runs occupied 790 seconds. That interval excludes remote preparation, standalone tests, downloads and reporting. The service was stopped before the runs and the temporary replicas were closed afterward. The slot image remained identical across all 457,320,868 bytes. See the [integrity record](guard73.json).

## Protocol

The [plan](frozen73.json) fixes input hashes, program libraries, timing settings, eligibility checks, order and selection rule. The [decision](selection73.json) records the choice from the familiar cases before the first new prompt was served. Only the **cost** variant was used as the new policy on the three new questions. The control has the same libraries and uses the older decision rule. The original installed configuration has a different implementation and a four-proposal limit.

| Order | Process labels | Purpose |
|---|---|---|
| 1–4 | `verify73a`, `ref73a`, `cost73a`, `max73a` | Sampler audit, previous policy, cost-based prefix, then maximum allowed width. Uses the prior Go and Rust prompts. |
| 5–7 | `j1xbase`, `j1xold`, `j1xnew` | Python inventory adjustments |
| 8–10 | `j2xnew`, `j2xold`, `j2xbase` | Rust byte padding |
| 11–13 | `j3xold`, `j3xnew`, `j3xbase` | Go counting names. The optional final installed period fit the budget. |

Each period uses one fresh server on loopback and one streaming client. The OS page cache is shared. A long pair starts with a restore of the 132,270-token snapshot. Both long requests have 132,227 prompt tokens, with 132,159 or 132,223 cached. The first generates 63 tokens and the second 44. Every coding question has zero cached prompt tokens and 128 actual output tokens.

Development periods use one warm long pair followed by Go, long pair, Rust, long pair. The new-question periods use two warm long pairs, then one coding reply and one long pair. The [previous questions](../../scripts/fresh_compute_cases.py) are excluded from the [fresh comparison](../../scripts/fresh_spec_cases.py).

## How to read the files

- `learn.jsonl` records warm-ups. `exposure.jsonl` records coding replies and returns to long context. Times ending in `_ns` are relative client clocks. The second long response's `through_body_ns` includes the restore and both replies. Counting it on both rows double-counts the first reply.
- The 127 differences between content events determine each coding reply's decode speed and mean ITL. Group summaries use the medians of per-reply values. P95 is the nearest rank on the pooled gaps, including near-simultaneous tokens in one burst.
- `events.txt` contains allowlisted numeric lines. `PC64` records actual generation passes. `PC61` details verified draft blocks, rollback and recovery. A final step can have zero proposals. It still contributes one token. We reconcile verified progress against the client rather than inferring a pass boundary from an arbitrary time gap.
- `D73` covers eligible speculative steps, including the instrumented prior policy. `built` counts positions computed by DSpark, `room` the output cap truncated to five, `issue` the prefix sent to the target and `kept` the number of accepted draft tokens. Scores `p4` and `p5` and the estimated marginal cost `premium` use per mille. The scores reflect the raw confidence product before the history blend. A zero can indicate a branch that did not compute that score.
- `draft_us` covers drafting through draft selection. `verify_us` covers subsequent target work up to the acceptance callback, including target selection. `ds_us` and `ts_us` are the two nested sampler counters. Never add them to their parent intervals. `df/dn` and `tf/tn` count accelerated versus observed draft and target choices. `checked` counts direct reference comparisons. Full reply latency includes additional client and server work.
- `*.quota.csv` and `*.faults.csv` are secondary host diagnostics. The data includes no raw conversation, served responses, credentials or slot contents. [fixtures.csv](fixtures.csv) contains separate CPU-only tests with synthetic models.

## Reproduction

With Python 3.10 or newer, run these in the root checkout. Matplotlib is needed only for the plot.

```bash
python3 analysis/spec_policy.py
python3 analysis/fifth_position.py
python3 -m unittest discover -s analysis -p 'test_spec_policy.py'
python3 -m unittest discover -s scripts -p 'test_fresh_spec_cases.py'
python3 analysis/plot_spec_policy.py
```

The analysis checks hashes, clock order, matching payloads, first-response cache state, prefix sizes and accepted counts, output caps, logged decisions, verification coverage and recovery. It omits relative speedup for mismatched outputs. The post-test fifth-position diagnostic cannot predict end-to-end time for a different schedule.
