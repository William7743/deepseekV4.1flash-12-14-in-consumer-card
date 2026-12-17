# S4000 experiment records · 17 December 2026

[Results](../../docs/residency.md) · [Run instructions](../../experiments/residency/README.md) · [Offline report](../../analysis/residency_sweep.py) · [Engine preflight](../../docs/engine-compatibility.md)

## Test boundaries

| Location | What is included |
|---|---|
| `long-first` | The 132K setup and matched trials, then the coding experiments, then the repeated branch study. |
| `code-first` | A new process. Coding setup and comparisons first, followed by the long continuation setup and pairs. |
| `fixed` | Separate four-proposal build without lab controls. Four coding primers, six measured coding replies, four subsequent X/Y rounds. |
| `restored` | Four pairs after restoring the original two-proposal general-purpose service and its final restore metadata. |
| `engine/magnitude.json` | Installed 0.3.32 hardware and local GGUF assessment. No generated reply or speed estimate. |
| `expert-hints.csv` | Offline causal prediction counts. `recent=4` uses four rounds of history and suppresses hints for IDs seen in those rounds. |
| `kernels` | First overlap attempt in mirror and mirror2. Recent rows first in tail. Three repeats with the fragmentation fallback in adapt-1 through adapt-3. Dense contains two runs per graph setting, in forward and reverse order. |

## Match the work before comparing speed

All HTTP measurements record durations and digests. The data excludes request content, tool bodies, model outputs, model files, slot files and network credentials. For a single request, mean token interval equals the time between first and last nonempty content events divided by output count minus one. Decode rate is its reciprocal. The probes require one such event per output token. A P95 gap is the nearest-rank 95th percentile of individual content gaps pooled within an index and setting. The offline report takes medians of per-request metrics and retains complete series alongside matched pairs.

The two 132K calls use 63 and 44 outputs. `setup.jsonl` includes three warm-up trials and a shadow check. In `kv-pairs.jsonl` each restore is recorded on both responses and is outside their individual timers. In `branches.jsonl`, count the restore once. `issue_offset_ns` and `through_body_ns` use the start of the entire two-request session as their origin. Four preparation trials precede four scored pairs. The two policies compare the already loaded branch with explicitly refreshing the slot. Check both cached input counts and answer hashes.

`code-setup.jsonl` contains four preparation requests. `code-sweep.jsonl` is an eight-setting screen in forward and reverse order. Keep its observed reads. In `graph-check`, `two-check` and `joint-check`, each adjacent pair has one control and one candidate. Exclude an entire pair if either arm has different inputs, outputs, draft counters, cache reuse, or nonzero process storage reads. One background build coincided with the third pair of `joint-check`. The JSON report exposes the full comparison and a sensitivity check excluding trials 4 and 5.

`route-counts.csv` aggregates at a change of the diagnostic mask. The last mask may have no subsequent flush. The analysis uses the four complete width-five graph-only windows (mask 99967) for which all transitions were logged. If a setting repeats, one counter row spans multiple requests. The counters include gate submissions with at least one GPU route. `ready_assignments` counts individual token/expert assignments eligible before applying the placement cap. `selected_assignments` counts the ones actually selected, before doubling work for fused gate and up. `above18` counts eligible submissions exceeding the original 18-route fusion limit.

The model, device, service and compiler checks are specific to these builds. Repeat the measurements before drawing conclusions about different cards or workloads.
