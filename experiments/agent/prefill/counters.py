"""Extract only aggregate verification markers from a private server log."""
import argparse
import json
from pathlib import Path
import re


def counters(lines):
    result = {}
    for line in lines:
        if any(bad in line for bad in ("S4 grouped mismatch", "S4 host8 mismatch",
                                       "S4 AMX mismatch", "GGML_ASSERT", "GGML_ABORT")):
            raise ValueError("verification failed")
        for label, pattern, names in (
            ("amx", r"S4 AMX calls=(\d+) positions=(\d+) elements=(\d+) verify=1",
             ("calls", "positions", "elements")),
            ("host8", r"S4 host8 calls=(\d+) elements=(\d+) verify=1 shape=\d+,\d+,\d+,\d+",
             ("calls", "elements")),
            ("wide8", r"S4 wide8 calls=(\d+) elements=(\d+) skip=(\d+) verify=1 width=\d+ gpu=\d+ t=\d+",
             ("calls", "elements", "deferred")),
            ("group", r"S4 final grouped (\d+) verified=(\d+)", ("assigned", "verified")),
        ):
            m = re.fullmatch(pattern, line.strip())
            if m:
                value = dict(zip(names, map(int, m.groups())))
                if label in result and (label == "group" or any(value[k] <= result[label][k]
                                               for k in names if k != "deferred")):
                    raise ValueError("repeated or decreasing counter")
                result[label] = value
    if "group" not in result:
        raise ValueError("missing final counter")
    if result["group"]["verified"] not in (0, result["group"]["assigned"]):
        raise ValueError("partial verification")
    if not result["group"]["verified"] and not result.keys()-{"group"}:
        raise ValueError("no verification run")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    args = p.parse_args()
    with args.log.open(errors="replace") as f:
        print(json.dumps(counters(f), sort_keys=True))
