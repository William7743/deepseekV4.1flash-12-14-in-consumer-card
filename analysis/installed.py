"""Check the final single-service run and the GPU multi-position experiment."""

import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

from recheck import expected_hashes, load_jsonl, summary, validate
from tensor_validation import DATA, require


def verify_live(cert, records, previous):
    require(
        cert["profile"] == "tensor-engram"
        and cert["release"] == "97a6cce5ff79684b7e778993f73971283411ecc6",
        "Wrong release",
    )
    require(cert["model"] == previous["model"], "Changed model")
    require(
        cert["weight_bytes"] == 298014272672 and cert["shards_checked"] == 6,
        "Weight receipt changed",
    )
    require(
        cert["weight_revision"] == "82dd7161eb985b16fb3035f434a359398c3888fa",
        "Wrong weight revision",
    )
    fields = {
        "context": 1048576,
        "slots": 1,
        "max_draft": 2,
        "threads": 14,
        "expert_slots": 3450,
        "expert_assignment_target_pct": 67,
        "query_b_rows_pct": 60,
        "engram_rows_pct": 80,
        "exit_status": 0,
    }
    require(all(cert[k] == v for k, v in fields.items()), "Changed settings")
    require(
        cert["backend"] == "MUSA0" and cert["device"] == "MTT S4000", "Wrong device"
    )
    checks = cert["profile_checks"]
    require(
        len(checks) == 6 and all(v is True for v in checks.values()),
        "Missing runtime check",
    )
    require(cert["smoke_answers"] == ["4", "Paris"], "Wrong smoke answers")
    kv = cert["kv"]
    require(
        kv["reused"] == kv["saved_tokens"] == kv["restored_tokens"] == 22
        and kv["same_next_piece"] is True
        and kv["continuation_tokens"] == 1
        and kv["input_tokens"] == 28
        and kv["bytes_written"] == kv["bytes_read"] > 0,
        "KV mismatch",
    )
    require(
        len(cert["held_out"]) == len(previous["held_out"]) == 3,
        "Missing held-out answer",
    )
    for sample, control in zip(cert["held_out"], previous["held_out"]):
        require(
            all(
                sample[k] == control[k]
                for k in ("task", "prompt_tokens", "completion_tokens")
            )
            and sample["output_sha256"] == control["hybrid_sha256"]
            and sample["matched"] is True
            and sample["cached_tokens"] == 0,
            "Unexpected response on " + sample["task"],
        )
    rows = validate(records, "installed", expected_hashes())
    require(
        len(rows) == 8 and all(v["read_total_bytes"] is not None for v in rows),
        "Missing counters",
    )
    require(
        all(v["read_total_bytes"] == 0 for v in rows[-4:]),
        "Warm run includes storage reads",
    )
    return summary(rows), summary(rows[-4:])


def groups(path):
    groups = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            d, k, n, positions, method = [
                int(r[key])
                for key in (
                    "positions_per_expert",
                    "input_width",
                    "output_width",
                    "positions",
                    "implementation",
                )
            ]
            require(
                d in (2, 3)
                and (k, n) in [(5120, 2304), (2304, 5120)]
                and positions in (6, 12, 24)
                and method in (0, 1, 2),
                "Invalid repeated projection case",
            )
            q = groups[d, k, positions][method]
            require(
                int(r["pass"]) == len(q) + 1
                and int(r["mismatches"]) == 0
                and int(r["tested"]) == n * positions
                and float(r["median_us"]) > 0,
                "Failed repeated projection check",
            )
            q.append(float(r["median_us"]))
    require(
        len(groups) == 12
        and all(
            len(group) == 3 and all(len(s) == 2 for s in group.values())
            for group in groups.values()
        ),
        "Missing shape or reverse pass",
    )
    return {k: [statistics.median(v[i]) for i in range(3)] for k, v in groups.items()}


def main():
    def read_json(p):
        return json.loads(p.read_text(encoding="utf8"))

    cert = read_json(DATA / "installed-checks.json")
    prev = read_json(DATA.parent / "release-checks.json")
    a, b = verify_live(cert, load_jsonl(DATA / "live-engram.jsonl"), prev)
    for tag, x in (("All eight", a), ("Last four", b)):
        print(
            f"{tag}: {1000 * x['median_request_itl_s']:.2f} ms ITL, {1000 * x['pooled_interval_p95_s']:.2f} ms pooled P95, {x['median_decode_tokens_per_s']:.2f} tok/s, {x['read_total_bytes'] / 1e9:.3f} GB"
        )
    shape = groups(DATA / "repeated-gpu.csv")
    print(
        "128-thread shared-unpacking wins",
        sum(v[1] < v[0] for v in shape.values()),
        "of",
        len(shape),
    )
    print("Checksums for the tested engine relative to this checkout")
    manifest = read_json(DATA / "engram-manifest.json")
    require(len(manifest) == 37, "Incomplete build manifest")
    root = Path(__file__).resolve().parents[1]
    for k, v in manifest.items():
        src = (root / k).resolve()
        require(root in src.parents and src.is_file(), "Unexpected source path")
        binary = src.read_bytes()
        require(
            hashlib.sha256(binary).hexdigest() == v
            or hashlib.sha256(binary.replace(b"\r\n", b"\n")).hexdigest() == v,
            f"Code differs from 97a6cce at {k}",
        )
    print("All", len(manifest), "tested sources match")


if __name__ == "__main__":
    main()
