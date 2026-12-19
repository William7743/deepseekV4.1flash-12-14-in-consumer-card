# Target graph and synchronization measurements

[Report](../../docs/verification.md) · [Implementation](../../experiments/verification/README.md) · [Audit](../../analysis/verification.py) · [Pass matching](../../analysis/verification_cost.py)

The experiment uses one 48 GiB MTT S4000, a 15-core CPU quota, a 100 GiB memory limit and one active slot. The [plan](frozen76.json) includes the software digests, fixed prompt-file digest, selection rule and launch order. The [decision](selection76.json) was made before the [new prompts](../../scripts/fresh_verify_cases.py) were transferred. The rule was written during the separate numerical check after taking the initial meter trace and before measuring the two competing pilot configurations. The initial meter was used for diagnosis and the calibration denominator. No new coding result was used to select the configuration.

| Role | Process | What it contributes |
|---|---|---|
| Prior instrumented build | [meter76a](meter76a/events.txt) | Familiar Go and Rust timings, target and route diagnostics |
| Duplicate numerical work | [audit76a](audit76a/events.txt) | Bitwise checks on GPU and host computations, excluded from selection |
| Host-side changes | [host76a](host76a/events.txt) | Panel reuse, direct reads and fewer synchronization points |
| Additional GPU pairing | [pair76a](pair76a/events.txt) | Same changes plus a paired device kernel |

The prior meter and the two candidates agreed on prompt, text and usage. The additional pairing needed to beat the simpler variant by more than 1% on the worse of its two paired speed ratios. The host variant was selected. The [CPU microbenchmark](tiles.txt) includes all 12 shape and width checks.

The nine fresh replicas use `w01`, `w02` and `w03`. The `base` suffix means the installed profile, `old` the matched binary with the new switches off, and `new` the chosen configuration. Order rotates across cases. The [integrity record](guard76.json) covers 78 seconds of profiling including its build, 10 seconds for the device build and CPU check, and 757 seconds for the integrated build and remaining tests. This totals 845 seconds. It excludes engineering between these windows and is not an estimate of the instance bill.

## Reading the counters

- `PC64` opens a target pass. `P76` records its leader's clocks in nanoseconds. A pass verifying five proposals uses six positions. Prompt-tail graphs before the first pass marker are excluded from the pass averages. A final ordinary step with no draft still counts toward client time.
- `D73` reports each draft and its enclosing verification phase in microseconds. `D74` records extra cost-gate decisions. A width bounded by the remaining output allowance can differ from the normal cap.
- `P76 route` covers the routed node through ordered reduction. Its nested `join` span can include GPU synchronization, shared projection collection and bookkeeping. `wait` measures time spent by the leader at OpenMP barriers across the graph. `idle` includes waiting for published work and processing completions. These durations overlap. Do not add them to graph duration.
- `P76 cuts` counts mapped rows used directly, `pack` counts activation panels, and `batches` counts skipped individual dispatch points. `G76` is a whole-request summary including eligible short prompt tails. It counts paired jobs, reference-checked output values and mapped rows.
- `S51`, `S52`, `V75`, `R25` and `E20` preserve the [weight cache measurements](../rattle-reserve/README.md). Client JSONL contains relative times, counts and digests only. The slot file, messages, generated text and raw logs stay private.

## Client procedure

Start the [dedicated server](../../experiments/verification/README.md#run) for a single period. Use an equivalent local `SNAP` and corresponding two-request long history `CASE`, with a private writable `LAB`. The [public measurement client](../../scripts/first_trials.py) can issue both studies' prompts. The server-side driver used in the lab has its own digest in each manifest.

```bash
case "$PERIOD" in
  meter76a|audit76a|host76a|pair76a|audit77a|plain77a|dma77a|pump77a)
    warm=L; seq=k03,L,k02,L ;;
  [wx][1-3]xbase|[wx][1-3]xold|[wx][1-3]xnew)
    warm=L,L; seq="${PERIOD:0:1}0${PERIOD:1:1},L" ;;
  *) exit 2 ;;
esac
dest="$LAB/$PERIOD"
mkdir "$dest"
phase() {
  python3 scripts/first_trials.py --pid "$PID" --port 18082 --allow-ram-cache \
    --slot "$SNAP" --cases "$CASE" --mode "$PERIOD" --timeout 450 \
    --epoch "$1" --schedule "$2" --out "$dest/$3.jsonl" \
    --faults "$dest/$3.faults.csv" --quota "$dest/$3.quota.csv"
}
phase 1 "$warm" learn
phase 10 "$seq" exposure
```

Stop that server and wait for it to exit before starting the next period. Each `L` restores the long slot and runs two continuations. The prompt cache for the coding request must return zero cached tokens. The operating system page cache remains intact. Use a new withheld set when measuring generalization.

The archived versions of `panel76.h` and `check_panel76.c` had a single CRLF on the last line. The Git tree and installed header use LF. The audit recreates that original final line ending only when comparing with the raw input digest. Run `python analysis/verification.py` to reproduce the offline audit.
