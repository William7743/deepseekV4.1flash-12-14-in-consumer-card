# Transfer and fifth-position decision records

[Report](../../docs/verification.md) · [Implementation](../../experiments/verify-waits/README.md) · [Audit](../../analysis/verify_waits.py) · [Three fresh cases](../../scripts/fresh_wait_cases.py)

The [manifest](frozen77.json) was written after building the profiles, before the first calibration process. All experimental arms shared one instrumented binary, the previous direct host reduction and the same cache configuration. The installed profile was a separate reference. The [previous Go and Rust pilot](../verification/host76a/events.txt) supplied a common calibration denominator and answer digests.

## Selection

| Familiar input | Previous host pilot | Veto off | Veto off + contiguous copy | Veto off + copy + early polling |
|---|---:|---:|---:|---:|
| Go | 27.36 | 27.90 | 27.34 | 27.72 |
| Rust | 33.78 | 33.50 | 33.37 | 33.19 |

All speeds are client decode tokens/s. Each eligible variant was scored by its worse speed ratio to the previous pilot. The [selection](selection77.json) prefers the simpler variant within 0.5% of the highest score. Only removing the additional fifth-position veto advanced. That is why the normal measured runs have no `M77` or `I77` entries.

- [Numerical comparison](audit77a/events.txt) compared 1,000,366,080 bytes of output from the contiguous device-to-host path with the original mapped stores. It also checked 24 direct reads. Duplicate work excluded this process from timing selection.
- [Mapped stores](plain77a/events.txt), [contiguous copy](dma77a/events.txt) and [early polling](pump77a/events.txt) were separate calibration processes. The early poll variant issued 10,380 nonblocking polls. Only 220 returned events, covering 263 completions. Remaining read completions followed the original collection path.
- For the fresh cases, `base` is the installed preset, `old` the optimized host configuration with the additional Rattle gate, and `new` the same configuration with that gate off. The cost scheduler and target verification are always active in the two experimental arms. See the [client procedure](../verification/README.md#client-procedure).

## Input timing correction

The retained [original export](guard77.json) has one known error. Its `transfer_time` field read the modification time of the previous trial's `fresh76.json`. The [file metadata record](transfer77.json) includes both file hashes, both nanosecond modification times and the exact hashes of this plan, decision and original export. The offline audit requires the erroneous value to match the prior file and checks the correct ordering independently.

On 19 December 2026 UTC the decision file was written at 10:42:42.379, the new input file at 10:42:45.999 and the first new server period began in the second starting at 10:42:46. The uploaded request digest matches the manifest. The timing correction did not change the prompts, configuration or measurement records.

## Separate repeat

[clock77a](clock77a/exposure.jsonl) ran the already seen Python case again with target timing disabled. Its [profile](clock77-plan.json) matched `x1xold` except for `S76_CLOCK=0` and the directory name. It produced 31.05 tokens/s versus 31.31 on first exposure. The difference cannot isolate instrumentation cost from normal variation. This result is excluded from both the threshold count and the long-context comparisons.

The primary trial took 812 seconds, including the build and calibration. The [repeat exit record](clock77-guard.json) brings the second window to 871 seconds. All 14 replicas exited. The original snapshot matched its archived copy. Run `python analysis/verify_waits.py` from the repository root for the full audit.
