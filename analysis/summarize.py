import argparse
import csv
import json
import math
import statistics
import zipfile
from pathlib import Path

TAGS = (
    "affinity2",
    "control",
    "specflow",
    "twoflow",
    "confcheck",
    "finalmeasure",
    "dmaflow",
    "headflow",
)
BASE = Path(__file__).resolve().parent


def extract(archive, out=BASE):
    with zipfile.ZipFile(archive) as z:
        runs = list(
            csv.DictReader(
                z.open("itl/runs.csv").read().decode("utf-8-sig").splitlines()
            )
        )
        lookup = {(r["test"], int(r["idx"])): r for r in runs}
        records = []
        for tag in TAGS:
            for i in range(1, 99):
                name = f"itl/{tag}/{i:03}.json"
                if name not in z.namelist():
                    break
                raw = json.loads(z.read(name))
                run = lookup[(tag, i)]
                prompt = raw.get("usage", {}).get("prompt_tokens")
                completion = raw.get("usage", {}).get("completion_tokens")
                cached = (
                    raw.get("usage", {})
                    .get("prompt_tokens_details", {})
                    .get("cached_tokens", 0)
                )
                ts = raw.get("ts", [])
                gaps = [round((b - a) * 1000, 6) for a, b in zip(ts, ts[1:])]
                records.append(
                    {
                        "profile": tag,
                        "idx": i,
                        "task": raw.get("task"),
                        "mode": raw.get("mode"),
                        "block": raw.get("block"),
                        "primer": raw.get("primer"),
                        "prompt_tokens": prompt,
                        "completion_tokens": completion,
                        "cached_tokens": cached,
                        "ttft_s": raw.get("ttft"),
                        "tokens_per_s": raw.get("tps"),
                        "mean_client_itl_ms": raw.get("itl_ms"),
                        "reported_p95_gap_ms": raw.get("p95"),
                        "reported_max_gap_ms": raw.get("maxgap"),
                        "decode_read_bytes": raw.get("read_decode"),
                        "prefill_read_bytes": raw.get("read_prefill"),
                        "decode_faults": raw.get("decode_faults"),
                        "output_sha256": raw.get("output_sha256"),
                        "runs_text_sha256": run.get("text_hash"),
                        "timestamps_relative_s": [round(x, 9) for x in ts],
                        "gaps_ms": gaps,
                    }
                )
        (out / "data.jsonl").write_text(
            "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in records),
            encoding="utf8",
        )
        for letter in "XY":
            (out / f"prompt-{letter}.json").write_bytes(
                z.read(f"practice/prompt-{letter}.json")
            )
    return len(records)


def nearest_rank(values, p):
    if not values:
        raise ValueError("empty sample")
    return sorted(values)[max(0, math.ceil(p * len(values)) - 1)]


def valid(rows):
    for r in rows:
        if (r["prompt_tokens"], r["cached_tokens"], r["completion_tokens"]) != (
            34,
            0,
            32,
        ):
            raise ValueError(f"invalid token/cache counts {r['profile']}#{r['idx']}")
        if len(r["gaps_ms"]) != 31 or len(r["timestamps_relative_s"]) != 32:
            raise ValueError(f"invalid gap count {r['profile']}#{r['idx']}")
        if r["output_sha256"] != r["runs_text_sha256"]:
            raise ValueError(f"hash mismatch {r['profile']}#{r['idx']}")
        times = r["timestamps_relative_s"]
        if any(not math.isfinite(x) or x < 0 for x in times):
            raise ValueError("invalid time")
        if any(
            abs((b - a) * 1000 - g) > 0.00001
            for a, b, g in zip(times, times[1:], r["gaps_ms"])
        ):
            raise ValueError("gaps disagree with time series")
        if not math.isclose(
            r["mean_client_itl_ms"], 1000 * (times[-1] - times[0]) / 31, abs_tol=1e-5
        ):
            raise ValueError("invalid mean ITL")
        if any(
            b < a
            for a, b in zip(r["timestamps_relative_s"], r["timestamps_relative_s"][1:])
        ):
            raise ValueError("nonmonotonic timestamps")


def summarize(rows):
    valid(rows)
    return {
        "n": len(rows),
        "median_request_mean_itl_ms": statistics.median(
            r["mean_client_itl_ms"] for r in rows
        ),
        "pooled_gap_p95_ms": nearest_rank(
            [g for r in rows for g in r["gaps_ms"]], 0.95
        ),
        "median_tokens_per_s": statistics.median(r["tokens_per_s"] for r in rows),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--extract", help="source raw.zip")
    p.add_argument("--data", default=str(BASE / "data.jsonl"))
    a = p.parse_args()
    if a.extract:
        print(f"extracted {extract(a.extract)} records to {BASE}")
        return
    rows = [
        json.loads(x)
        for x in Path(a.data).read_text(encoding="utf8").splitlines()
        if x.strip()
    ]
    valid(rows)
    for tag in TAGS:
        group = [r for r in rows if r["profile"] == tag]
        if not group:
            continue
        if tag == "affinity2":
            warm = [r for r in group if not r["primer"]]
            print(
                tag,
                "four non-primer default",
                json.dumps(summarize([r for r in warm if r["mode"] == "default"])),
            )
            for mode in ("1", "0"):
                print(
                    tag,
                    "CPU group " + mode,
                    json.dumps(summarize([r for r in warm if r["mode"] == mode])),
                )
        else:
            print(
                tag,
                "last four requests",
                json.dumps(summarize(sorted(group, key=lambda r: r["idx"])[-4:])),
            )
        print(tag, "full run including warmup", json.dumps(summarize(group)))


if __name__ == "__main__":
    main()
