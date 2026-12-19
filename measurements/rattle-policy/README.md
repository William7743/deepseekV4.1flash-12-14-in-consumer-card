# Rattle gate measurement records

[Findings](../../docs/rattle.md) · [Rattle and AnTT sources](../../experiments/rattle-policy/README.md) · [Audit](../../analysis/rattle_policy.py) · [Follow-up](../rattle-reserve/README.md)

## Provenance and scope

The [manifest](frozen74.json) fixes request hashes, server library hashes, profile switches, selection rule and run order. The [choice](selection74.json) was recorded before transferring the new questions. All 13 processes exited cleanly. The [integrity checks](guard74.json) compare the entire 457,320,868-byte slot with its source. From integrated server build to last exit took 859 seconds. The time excludes the earlier host-side Rust, AnTT and Stage 0 work and subsequent analysis. It is not the total instance rental time.

- [Generator identity](compiler/compiler74.json), [Stage 0 diagnostics](compiler/rt2.txt), [backend theorem](compiler/proof.txt) and [assembly check](compiler/compiled.txt). The shell output substitutes a generic work directory for the temporary host path.
- [Six arithmetic statements](compiler/guard-final.txt), [deliberately wrong rounding](compiler/negative.txt), [generated table](compiler/threshold.bin) and [120 synthetic streams](fixtures.csv). The generated table has one byte per cost and confidence pair.
- [Familiar prompts](../../scripts/fresh_compute_cases.py) ran before the new cases. The calibration runs were [duplicate rank check](verify74a/events.txt), [matched control](ref74a/events.txt), [fifth only](gate74a/events.txt) and [fourth plus fifth](two74a/events.txt). The last two were compared on the smaller of their two speed ratios to the control. The more complicated rule needed a greater than 1% advantage. Only the fifth-position rule advanced.
- [Fresh questions](../../scripts/fresh_rattle_cases.py) used independent Python, Rust and Go tasks. Tags ending in `base` use the installed configuration. Tags ending in `old` and `new` use the same cost-controller binary with the extra gate off and on. Each appears once per question. New prompts used no cached prompt tokens. No global page-cache flush was requested.

## Client procedure

Use the [single-client setup](../../experiments/compute/README.md#run-the-comparison) with the private snapshot, its associated two-request long continuation file and the active replica PID. Run this Bash fragment from the repository root once for each entry in the frozen order. The public client accepts both experiments' prompts. The lab used a host-local driver whose hash is in the manifest.

```bash
case "$PERIOD" in
  verify74a|ref74a|gate74a|two74a|ref75a|large75a|warm75a) warm=L; seq=k03,L,k02,L ;;
  [yz][1-3]xbase|[yz][1-3]xold|[yz][1-3]xnew) warm=L,L; seq="${PERIOD:0:1}0${PERIOD:1:1},L" ;;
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

Each `L` restores a 132,270-token slot and sends two continuation requests. The `learn` phase establishes the conversation history, excluding new coding prompts. The `exposure` phase records the first new coding request and the immediate long return. Each directory includes JSONL timing arrays, usage, text and payload digests, cgroup CPU counters, page-fault counters and selected numeric server events. The private slot, historical messages, raw server logs and generated text are excluded. Use your own compatible history to repeat the procedure. These public prompts are now known, so a fresh generalization test needs different withheld questions.

From the repository root run `python analysis/rattle_policy.py` to audit recorded data without a GPU. The timing uses 127 adjacent intervals between 128 nonempty text events and checks the completion token count separately. These streams support that accounting. An arbitrary streaming API may group several tokens in one event.
