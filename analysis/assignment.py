"""Count exact-match replies and summarize the S4000 expert assignment sweep."""

from collections import defaultdict

from hybrid import read_groups, read_jsonl, summarize


def grouped():
    refs = {r["task"]: r["output_sha256"] for r in read_groups()["rebuild-xy"]}
    data = read_jsonl("measurements/caps.jsonl")
    if len(data) != 26:
        raise ValueError("Expected six primer requests and twenty measurements")
    groups = defaultdict(list)
    for idx, record in enumerate(data):
        if (
            record["task"] != "XY"[idx % 2]
            or record["idx"] != idx + 1
            or record["primer"] != (idx < 6)
            or record["output_sha256"] != refs[record["task"]]
        ):
            raise ValueError("Unexpected output, order or primer flag")
        if not record["primer"]:
            groups[record["cap"], record["cold"]].append(record)
    if len(groups) != 5 or any(len(g) != 4 for g in groups.values()):
        raise ValueError("Incomplete sweep")
    return groups


if __name__ == "__main__":
    print("cap   residency check    ITL ms   P95 ms   tok/s  process reads GB")
    for (cap, extra), group in sorted(grouped().items()):
        itl, p95, rate = summarize(group)
        read = sum(row["read_bytes"] for row in group) / 1e9
        print(
            f"{cap:2}%   {bool(extra)!s:14}  {itl:8.2f} {p95:8.2f} {rate:7.2f} {read:15.4f}"
        )
