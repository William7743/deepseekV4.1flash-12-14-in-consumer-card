"""Reuse five frozen request prefixes on the same host and filesystem."""

from pathlib import Path
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "index", type=Path, help="Run directory containing the first series"
    )
    ap.add_argument(
        "overlap", type=Path, help="Run directory containing the long8 extension"
    )
    ap.add_argument("out", type=Path, help="New private directory, same filesystem")
    args = ap.parse_args()
    os.umask(0o077)
    args.out.mkdir(exist_ok=False)
    unique = []
    for n in (128, 512, 2048, 4096, 8192):
        base, tag = (args.index, "first") if n <= 4096 else (args.overlap, "long8")
        for suffix in ("private.json", "bin"):
            name = "s4kv-" if suffix == "bin" else ""
            target = args.out / f"{name}cases-{n}.{suffix}"
            orig = base / f"{name}{tag}-{n}.{suffix}"
            if not orig.is_file() or orig.is_symlink():
                raise ValueError(f"Missing regular snapshot {orig.name}")
            os.link(orig, target)
        work = [
            v
            for v in map(
                json.loads,
                (base / (tag + ".jsonl")).read_text(encoding="utf8").splitlines(),
            )
            if v["level"] == n
        ]
        ids = set(
            (
                r["input_sha256"],
                r["output_sha256"],
                r["prompt_tokens"],
                r["cached_tokens"],
                r["completion_tokens"],
            )
            for r in work
        )
        if len(work) < 3 or len(ids) != 1:
            raise ValueError(f"Unmatched responses at {n}")
        unique.append(work[-1])
    (args.out / "cases.jsonl").write_text(
        "".join(json.dumps(v) + "\n" for v in unique), encoding="utf8"
    )
    print("Checked five frozen conversation prefixes")


if __name__ == "__main__":
    main()
