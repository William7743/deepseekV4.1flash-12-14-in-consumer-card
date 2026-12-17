"""Compare a controlled code switch and its host memory reservation."""
import csv
from pathlib import Path


COLUMNS = ("s", "locked_kib", "rss_kib", "anonymous_kib", "file_kib", "pagetable_kib",
           "container_bytes", "unevictable_bytes", "oom_kills")


def summarize_memory(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError("invalid memory header")
        rows = []
        for r in reader:
            if None in r or any(not v or not v.isdecimal() for v in r.values()):
                raise ValueError("invalid memory counter")
            rows.append({k: int(v) for k, v in r.items()})
    if len(rows) < 2 or any(a["s"] >= b["s"] for a, b in zip(rows, rows[1:])):
        raise ValueError("need consecutive memory samples")
    if rows[0]["oom_kills"] != rows[-1]["oom_kills"]:
        raise ValueError("an OOM kill occurred")
    if rows[0]["locked_kib"] != rows[-1]["locked_kib"]:
        raise ValueError("locked range did not return to the original level")
    return dict(samples=len(rows), seconds=rows[-1]["s"] - rows[0]["s"],
                initial_locked_kib=rows[0]["locked_kib"], final_locked_kib=rows[-1]["locked_kib"],
                peak_locked_kib=max(r["locked_kib"] for r in rows),
                peak_unevictable_bytes=max(r["unevictable_bytes"] for r in rows),
                peak_container_bytes=max(r["container_bytes"] for r in rows),
                peak_pagetable_kib=max(r["pagetable_kib"] for r in rows))
