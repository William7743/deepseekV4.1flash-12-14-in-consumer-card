# S4000 single-user measurement index

[Interpretation](../../docs/lookahead.md) · [Build and rerun](../../experiments/lookahead/README.md) · [Locked schedule](lock27.json) · [Offline checks](../../analysis/lookahead_report.py)

## Comparison used for the report

The same 132,270-token private slot was restored before each long pair and each append probe. Each process first ran three long pairs. Each code question had zero prompt reuse, appeared once per arm and was followed by a pair of long continuations. Two synthetic tool-return requests then used the identical prefix with 256 or 1,536 new tokens. There were four fresh processes, 17 requests per process. Starting a fresh process does not flush the Linux file cache.

| Order | Build | Six long warm-up requests | Three new coding tasks and six long responses | Two synthetic tool returns |
|---|---|---|---|---|
| 1 | Previous | [A](a27base/learn.jsonl) | [n01, n03, n05](a27base/exposure.jsonl) | [A](a27base/append.jsonl) |
| 2 | Candidate | [A](a27trial/learn.jsonl) | [n01, n03, n05](a27trial/exposure.jsonl) | [A](a27trial/append.jsonl) |
| 3 | Candidate | [B](b27trial/learn.jsonl) | [n02, n04, n06](b27trial/exposure.jsonl) | [B](b27trial/append.jsonl) |
| 4 | Previous | [B](b27base/learn.jsonl) | [n02, n04, n06](b27base/exposure.jsonl) | [B](b27base/append.jsonl) |

The [public trial runner](../../scripts/first_trials.py) reproduces the schedule. The local measurement driver used for the lock also tracked private byte offsets. We left those offsets out of the exports. Its filenames and hashes identify the measured run. Use new hashes for a new build. Each result directory has relative timestamps, usage, response hashes, a sidecar with Linux page faults and a selection of numeric engine counters. Request bodies, raw activations, KV states, routing sequences and generated text remain private.

- `content_ns` contains arrival times relative to the HTTP call. `done_ns` and `total_ns` cover the terminal event and complete body.
- `read_bytes` measures reads charged to the server process between the start of the request and receipt of the complete body. `prefill_bytes` and `decode_bytes` split that counter at first text. Background work and finalization can fall into either time interval. These fields do not measure DRAM bandwidth.
- `restore_ms` and `slot_read_bytes` describe the restore once per trial. They repeat for both members of a long pair. Take `through_body_ns` on index 2 for the whole pair including restore. Never add both copies of the restore time.
- The locked comparison includes every response and requires matching hashes, token lengths, stream counts, cached positions, proposals and accepted counts. The main report has 34 paired requests. The 12 learning pairs are checked separately from timed outcomes.

## How the candidate was chosen

These runs used development questions d01, d05 and d09 or the familiar task C. Use them to examine mechanisms. Do not pool them with n01–n06.

| Directories | Variable or comparison |
|---|---|
| [ref1](ref1), [lean1](lean1), [phase1](phase1) | Earlier reference, smaller host housekeeping, initial overlap experiment |
| [trace1](trace1), [ahead1](ahead1), [gate1](gate1) | Aggregated routing diagnostic, predicted prefetch and a tighter admission filter |
| [pipe1](pipe1), [next1](next1) | Prompt read queues and early reads of the next selected projection |
| [conf1](conf1), [smart1](smart1) | Proposal policy changes. Five and one of the nine exposure hashes changed respectively. Both failed the comparison. |
| [shape1](shape1), [shape2](shape2), [shape3](shape3), [shape4](shape4), [shape5](shape5) | Fixed prefix and 128 or 1,280 new tokens. Earlier trials used no RAM prompt cache. The last one used actual server cache counts at the first microbatch. |
| [merge1](merge1), [carry1](carry1) | Both traffic classes in one process, then retaining direct-read frames across requests |
| [ref25](ref25), [back25](back25) | The same previous build before and after other trials. Median coding rates were 15.16 and 18.20 tokens/s. |
| [join25](join25), [pivot25](pivot25) | Grouped prefill with selected direct reads, then placement that recognizes the GPU's tiled path and overlaps host preparation |
| [cost25](cost25), [proof25](proof25), [draft25a](draft25a), [dense25a](dense25a) | Request-local hints, integrated MXFP4 verification, fast draft and a dense prefill split |
| [fixed26a](fixed26a), [quota26a](quota26a), [carry26a](carry26a) | 1,104 frames, 2,048 frames for larger prompts with a reduced host prior, then the same larger buffer with the original host prior. The larger choices read less overall but had higher median first-text wait. |
| [wave27a](wave27a), [merged27a](merged27a) | Ordered GPU projection tail, then combined candidate. The combined profile retained 1,104 frames. |
| [soona28](soona28), [latea28](latea28), [lateb28](lateb28), [soonb28](soonb28) | Separate post-lock test of earlier host preparation. It is excluded from the timed candidate. |

## Component checks

[Recompute](../../analysis/lookahead_micro.py) the selected [draft variant](micro/draft-411.csv), [GPU projection test](micro/ordered.txt) and [projection chain](micro/chain.txt). Draft filenames give the number of output rows unrolled, whether activation correction used the integer bias, and whether scales used a table. The 411 variant was selected. Ordered-kernel rows identify the repetition, block count, output rows, groups, positions, tail flag, mode, median and eighth of nine timed block means in microseconds, effective weight GB/s and unequal elements. Mode 0 is the previous tail. Modes 6 and 7 use two warps, with different output stores. The chain check pairs mode masks in both orders. Its five-position result uses the median of two medians per mask.

The [experimental early preparation patch](../../experiments/lookahead/experimental/stable-long.patch) is an optional diff on top of the measured device sources. It activates only after two similar long routing windows when all 3,450 device slots are complete, with `E28_STABLE=1`. Compare `learn.jsonl` trial 2 and the following `exposure.jsonl` in each direction. The affected long pair rose from 12.90 to 13.85 s on d01's schedule and 13.05 to 13.64 s on d05's, summing full HTTP times. First-text wait on the next request moved from 3.45 to 4.60 s and 5.68 to 5.31 s respectively. Earlier preparation did not provide a consistent benefit.
