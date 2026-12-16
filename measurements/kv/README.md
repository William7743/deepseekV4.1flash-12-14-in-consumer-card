# KV placement receipts

[Summary CSV](results.csv) · [Findings](../../docs/kv-placement.md) · [Build and replay](../../experiments/kv/README.md)

These are single-stream captures on one S4000. Each JSONL row contains a payload digest, an answer digest, usage, draft counters and 32 relative output arrival times. Per-request storage counters are in bytes. The OS page cache was left intact. The underlying context window was configured for 1,048,576 tokens. All the measured prompts here fit within 8,192.

| File | Records | Meaning |
|---|---:|---|
| [by-position](by-position.jsonl) | 32 | First mixed-precision kernel, indexed KV rows, 64 GPU query heads. Two orders at 128, 512, 2,048 and 4,096. |
| [half](half.jsonl) | 32 | Overlap implementation with 32 GPU heads. Replays the exact first four snapshots. |
| [grid](grid.jsonl) | 36 | Two orderings of host and 16, 32, 48 and 64 GPU heads at 512, 2,048 and 4,096. |
| [long8](long8.jsonl) | 16 | 32-head comparison repeating 4,096 and extending the conversation to 8,192. |
| [growth](growth.jsonl) | 5 | 48-head active GPU cache retained between the five restored prefixes, in ascending order. Includes disk reads. No paired control. |
| [confirm](confirm.jsonl) | 70 | Main confirmation, 60 timed calls plus 5 score checks and 5 settling calls. |
| [plain](plain.jsonl) | 20 | Unmodified server at 97a6cce. One settling and three timed calls per input length. |
| [scores](scores.txt) | 24 shapes | Independent GGML comparison of F16 keys with F32 queries over six row counts and four kernel tilings. The order label is the number of query heads that share each key read inside a subgroup. |

The 211 request records include repeated inputs, checks and calibration. Only positive pair numbers enter a comparison. For the confirmation round the four orders were host/shared/spare, spare/shared/host, spare/host/shared and shared/host/spare. Within each input length the three modes produced matching payload digests, prompt and cached counts, output lengths, generated text digests and draft counters.

The page count in a GPU epoch is the high-water count of 64 KiB pages retained. The capacity field is the number of usable expert triplets. A triplet occupies 11,612,160 bytes. The spare test permits the same KV pages in a separate reserved area. It can use four triplet equivalents while preserving all 3,450 experts. The shared test borrows that space from the expert region instead. The number of actual evictions can be lower than the high-water capacity because consecutive requests can retain the same ownership.

The counters object is a sample within the request. The telemetry object is the completed epoch at the next switch or shutdown. The upload count is in 1,024-byte rows. It counts transferred KV payload, excluding query vectors, offsets, returned scores and synchronization. Scratch buffers and host copies are outside the triplet count.

To recalculate the summary on a CPU-only machine, run `python3 analysis/kv_experiment.py --csv new-summary.csv` from the repository root with a new output filename. For subsetting pure host/shared pairs, see [kv_pairs.py](../../analysis/kv_pairs.py). The full audit checks the receipt types, shape checks, GPU mode, cap, query counts, generated-answer identity and timing. No raw chat text, request headers, host addresses or model-state snapshots are required.
