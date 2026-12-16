"""Repeat the three earlier held-out smoke checks on a local S4000 endpoint."""

import argparse
import hashlib
import http.client
import json
from pathlib import Path
import time


def request(client, path, payload=None):
    body = (
        json.dumps(payload, ensure_ascii=False).encode("utf8")
        if payload is not None
        else None
    )
    client.request(
        "POST" if body else "GET", path, body, {"Content-Type": "application/json"}
    )
    r = client.getresponse()
    if r.status != 200:
        raise RuntimeError(f"{path} HTTP {r.status}")
    return json.loads(r.read())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    baseline = (
        Path(__file__).resolve().parents[1] / "measurements" / "release-checks.json"
    )
    ref = json.loads(baseline.read_text(encoding="utf8"))
    c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=190)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    passed = 0
    try:
        props = request(c, "/props")
        if (
            props["total_slots"] != 1
            or props["default_generation_settings"]["n_ctx"]
            != ref["configured_context"]
        ):
            raise RuntimeError("Expected one slot and the configured 1M window")
        if request(c, "/v1/models")["data"][0]["id"] != ref["model"]:
            raise RuntimeError("Unexpected model")
        with args.out.open("x", encoding="utf8") as stream:
            for sample in ref["held_out"]:
                if request(c, "/slots")[0]["is_processing"]:
                    raise RuntimeError("The single slot is busy")
                payload = dict(
                    model=ref["model"],
                    messages=[{"role": "user", "content": sample["prompt"]}],
                    **ref["conditions"],
                )
                start = time.monotonic()
                r = request(c, "/v1/chat/completions", payload)
                elapsed = time.monotonic() - start
                digest = hashlib.sha256(
                    r["choices"][0]["message"]["content"].encode()
                ).hexdigest()
                u = r["usage"]
                cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
                same = (
                    digest == sample["hybrid_sha256"]
                    and cached == 0
                    and all(
                        u[k] == sample[k]
                        for k in ("prompt_tokens", "completion_tokens")
                    )
                )
                row = dict(
                    task=sample["task"],
                    matched=same,
                    prompt_tokens=u["prompt_tokens"],
                    completion_tokens=u["completion_tokens"],
                    cached_tokens=cached,
                    output_sha256=digest,
                    elapsed_s=round(elapsed, 5),
                )
                print(json.dumps(row, separators=(",", ":")), file=stream, flush=True)
                print(
                    row["task"],
                    "matched" if same else "changed",
                    digest[:12],
                    flush=True,
                )
                passed += int(same)
        if passed != 3:
            raise SystemExit("Held-out mismatch")
    finally:
        c.close()


if __name__ == "__main__":
    main()
