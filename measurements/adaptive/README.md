# Switch measurements

Recompute with `python3 analysis/adaptive_report.py --all`. The [manifest](runs.json) fixes the phase and request order for every process. The [verifier](../../analysis/switch_windows.py) checks every body digest, reply digest, usage value, acceptance count, content event, local clock and storage delta. It does not filter slow replies. Full text, generated IDs, route sequences, model files and slot images are excluded.

## Reading one record

- `workload` identifies one short question or the L1 → L2 pair. `trial` starts at zero in each phase. `index` starts at one per trial. `epoch` is a monotonically increasing label for each trial in a process. The server sees two requests per L trial. Its log uses request counters.
- All nanosecond fields in a record come from one monotonic client clock. `issue_offset_ns` and `through_body_ns` are measured from trial start. `headers_ns`, `content_ns`, `done_ns` and `total_ns` are measured from the individual HTTP send. The timestamp at each content event precedes JSON decoding.
- `slot_read_bytes` and `restore_ms` repeat on both L records. Count them once, on L1. `prefill_bytes` covers the server process read delta through first text. This includes placement work on that request. `decode_bytes` covers the rest of its body. Their sum is `read_bytes`. The counters do not include the explicit restore.
- `*.faults.csv` records the same process's minor and major fault deltas, including setup in the prefill period. A fault count is not a byte count. The archived server events contain only aggregate counters. Distinct visits are counted per expert, per layer and per forward. Coverage by assignment can differ because several positions may use the same expert.
- `mode=automatic` uses server-side dispatch. `mode=auto-ram` permits the second, separately reported 132,223-token prefix when the RAM prompt cache is enabled. Earlier control names identify manual experimental settings. The new launcher has no per-request control files.

## What each directory tests

| Directory | Change or check |
|---|---|
| original | Original admission on a mixed sequence, manual long and coding profiles |
| placement, lazy, partition, reverse | Joint selection, private anonymous zeroing, complementary CPU and GPU storage, startup order |
| balanced, growth | CPU and device overlap costs. The extra bank requested in growth did not activate. One build ran during that exploratory sequence. |
| automatic, lean | Request-boundary dispatch and omission of a redundant host weight layout |
| diagnostic | One separate page-residency comparison, with idle scans before and after the switch |
| draft, embedding, hinted | Retain draft weights, cache exact embedding rows, skip prefetch on a verified row hit |
| long-start | Reverse the order after adding profile drift checks |
| mapped-code, mapped-long | Prepare CPU mappings on plan changes. A build overlapped the first measured long request in mapped-long. |
| retire | Reclaim previous weights absent from both new profiles before placement |
| parallel | Parallel CPU read hints and eight-way embedding sets |
| staged-code, staged-long | Also prefetch new GPU owners before staging. The SQL phase alternates a new task immediately. |
| protected-code | Earlier prefill detection, parallel reclamation, a bounded host plan and deferred short-task replacement |
| cache-control | The same changes with the 2 GiB RAM prompt cache and an alternating TypeScript task |
| anchor-code, anchor-long | A temporary, bounded long-expert hold during unfamiliar short prompts. The optional memory series records the whole process, including the separate draft mapping. |
| light-code, light-long | Restore only known long expert pages and react to large shifts after one full short window |
| reserve-code, reserve-long | Include the last target shard and switch-time memory headroom in recovery. These are the two orders of the selected build with the prompt RAM cache disabled. |
| service-cache | Same selected build, 2 GiB prompt RAM cache. The TypeScript phase alternates immediately after the existing long workload. |
| live | New start of the installed service, 2 GiB cache, three C runs, three L pairs and three direct returns in each direction. This has its own first-exposure costs. |
| checks | Small deterministic checks of the host planner, bounded embedding cache and anonymous zeroing |

Earlier exploratory launches did not produce paired results. One request for 3,660 slots failed the reserve check. Another attempt to use a clamped 3,612 slots ended during its first response. The 3,450-slot runs retained here had complete responses. An earlier calibration shared the host with a resident fallback. The scored comparisons used the low-memory idle fallback instead. These data describe this device, workload order and process state. They are not a population estimate for arbitrary code.

The [binary digests](checks/measured-binaries.sha256) identify the six overlays inspected on the test host. The [source file digests](../../experiments/adaptive/fingerprints.txt) cover the nine incrementally patched upstream and device sources. The standalone headers and settings are stored next to the patches. Reapplying the patch chain to the pinned source reproduced the measured source contents. Recompiling the device library from the exported code on this host reproduced its SHA-256. The [host checks](checks/reserve-host.txt) cover both row widths, four- and eight-way sets, the routing planner, memory limit and zero-fill fallback. Different toolchains can produce different binaries.
