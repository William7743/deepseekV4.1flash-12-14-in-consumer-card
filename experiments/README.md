# Experiments left off by default

These patches are isolated probes for the [tensor build](../tensor/README.md). Apply one at a time to a separate checkout. Save the unmodified binaries before changing the working copy. The measurements listed here used the same compressed weights and single slot. Neither experiment is enabled by the release launcher.

## Start the next two reads when gate pages are missing

Apply [lookahead.patch](lookahead.patch) to the patched llama.cpp checkout, including the supplied host headers. A missing gate page triggers advisory reads for the same expert's up and down weights, after verifying the downstream weight shape, mapping, and shared router IDs.

```bash
git -C vendor/llama-tensor apply --check "$PWD/experiments/lookahead.patch"
git -C vendor/llama-tensor apply "$PWD/experiments/lookahead.patch"
cmake --build build-tensor --target llama-server -j 8
S4_TRIPLE_HINT=1 LEAN_PACK=1 bash tensor/serve.sh tensor
```

Three runs of the interval prompt produced the same 128-token answer. See [fan-long](../measurements/tensor/fan-long.jsonl) and the two reference runs [before](../measurements/tensor/rc-long.jsonl) and [after](../measurements/tensor/rc-reverse.jsonl). Median request ITLs were 100.78 ms before, 87.34 ms with the hint and 88.19 ms after. Pooled P95 gaps were 722.51, 759.3 and 718.7 ms respectively. The second reference came close to the hinted median while doing better on the tail. This provides little reason to keep the extra hints.

## Replace stale experts after a change of task

Apply [rolling.patch](rolling.patch) to this repository. The admission decision uses the last 32 short verification passes for each layer. An expert earns at most one hit in each pass. When all slots are full, a candidate needs at least six recent hits and a lead of three hits over an inactive victim. Protect the last ten passes, all current routes and any partly uploaded triplet. Replace at most one slot per layer per pass.

```bash
git apply --check experiments/rolling.patch
git apply experiments/rolling.patch
bash tensor/compile.sh
S4_ADAPT_CACHE=1 S4_ADMIT_MIN=6 S4_KEEP_AGE=10 LEAN_PACK=1 bash tensor/serve.sh tensor
```

Run the same patched build with `S4_ADAPT_CACHE=0` for the control. Inside one process run the short X/Y pair three times, then three 128-token interval responses and one more X/Y pair. Restart between profiles. The [two route digests](../measurements/tensor/mix-meta.json) agree over 11,920 layer records per process. The 819 replacements preserved the selected IDs and output hashes, yet the median ITL of the three coding requests rose from 75.42 to 93.29 ms. On returning to X/Y, the median rose from 136.35 to 171.50 ms, with 11.67 versus 17.10 GB read during those two complete requests.

The first six requests read 6.96 GB in the control and 50.78 GB in the adaptive run. The OS page cache differed. These measurements describe two observed runs and do not isolate the impact of an eviction. Use `python3 analysis/tensor_validation.py` to verify both.
