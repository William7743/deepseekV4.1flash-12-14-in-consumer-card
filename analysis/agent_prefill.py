"""Audit verification runs. Never infer speedups from diagnostic durations."""
from pathlib import Path
import json
import re
from agent_tools import rows, check, compare
from agent_kernels import check as replay

BASE = Path(__file__).resolve().parents[1]/"measurements/agent-ttot/prefill"


def account(counters, label):
    group = counters["group"]
    if (set(group) != {"assigned", "verified"} or type(group["assigned"]) is not int
            or group["assigned"] <= 0 or type(group["verified"]) is not int
            or group["verified"] != (0 if label == "host8" else group["assigned"])):
        raise ValueError("wrong group coverage")
    expected = {"group": set(), "amx": {"amx"}, "large": {"amx"}, "host8": {"host8"}}[label]
    if set(counters) != expected | {"group"}:
        raise ValueError("missing or unexpected verification counter")
    for key in expected:
        rec = counters[key]
        if (any(type(x) is not int or x <= 0 for x in rec.values())
                or rec["elements"] < rec["calls"]):
            raise ValueError("invalid verification counter")
        if key == "amx" and not (8*rec["calls"] <= rec["positions"] <= 2048*rec["calls"]
                                 and 2304*rec["positions"] <= rec["elements"] <= 5120*rec["positions"]):
            raise ValueError("unexpected shape")
    return group["verified"], sum(counters[k]["elements"] for k in expected)


def task(base, label, size):
    data = rows(base/label/f"tools{size}.jsonl")
    if (len(data) != 3 or data[0]["rows"] != size or not check(data)["valid"]
            or data[0]["seed"] != 219 or data[0]["cached_tokens"] != int(label == "large")):
        raise ValueError("incomplete fixture or different initial cache")
    return data


def report(base=BASE):
    counts = {}
    for label in ("group", "amx", "large", "host8"):
        counts[label] = account(json.loads((base/label/"verification.json").read_text()), label)
    bad = rows(base/"group/edit32.jsonl")
    if (check(bad).get("failed_index") != 1 or bad[0]["reply_sha256"] != bad[1]["reply_sha256"]):
        raise ValueError("missing failed edit")
    for n in (4, 86):
        ref = task(base, "group", n)
        compare(ref, task(base, "amx", n))
        if n == 4:
            compare(ref, task(base, "host8", n))
        else:
            other = task(base, "large", n)
            for a, b in zip(ref, other):
                for key in ("normalized_payload_sha256", "reply_sha256", "prompt_tokens",
                            "completion_tokens", "finish"):
                    if a[key] != b[key]:
                        raise ValueError("different tool exchange")
    ref = replay(rows(base/"amx/2048.jsonl"), 2048, "serial", [0, 2048, 2112])[0]
    matched = {}
    for profile in ("large", "host8"):
        first = replay(rows(base/profile/"first2048.jsonl"), 2048, "first", [0])[0]
        if (ref["payload_sha256"] != first["payload_sha256"]
                or not re.fullmatch("[0-9a-f]{64}", first["text_sha256"])):
            raise ValueError("changed input or malformed reply")
        matched[profile] = first["text_sha256"] == ref["text_sha256"]
    return dict(verified_rows_and_element_floors=counts, matched_first_reply=matched,
                valid_build_log_tasks=6, rejected_edits=1)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
