"""Check counterbalanced single-stream trials against the release recordings."""
from statistics import median

from decode_tuning import DATA, load, summarize, verify

FOLDER = DATA / "decode" / "matched"
ORDER = [0, 1, 3, 7, 7, 3, 1, 0, 3, 7, 0, 1, 1, 0, 7, 3]


def checked(path, warm, tasks, refs):
    rows = load(path)
    verify(rows, refs)
    expected = [(i, mode, i <= len(warm), task) for i, mode in enumerate(warm + ORDER, 1)
                for task in tasks]
    if [(r["round"], r["mode"], r["warmup"], r["task"]) for r in rows] != expected:
        raise ValueError("wrong number, task, mode or order")
    for r in rows:
        ref = refs[r["task"]]
        if any(r[k] != ref[k] for k in ["draft_tokens", "accepted"]):
            raise ValueError("draft path changed")
    return [r for r in rows if not r["warmup"]]


def tpot(row):
    t = row["timestamps_relative_s"]
    return (t[-1] - t[0]) * 1000 / (len(t) - 1)


def report(rows, label):
    control = [r for r in rows if r["mode"] == 0]
    for mode in (0, 1, 3, 7):
        arm = [r for r in rows if r["mode"] == mode]
        # In every block of four rounds, each task sees every mode once.
        if [r["task"] for r in arm] != [r["task"] for r in control]:
            raise ValueError("unmatched arms")
        delta = [tpot(a) - tpot(b) for a, b in zip(arm, control)]
        print(label, mode, " ".join(f"{k}={v:.4f}" for k, v in summarize(arm).items()),
              f"paired_delta_ms={median(delta):.3f}", "faster", sum(x < 0 for x in delta), "/", len(delta))


def main():
    refs = {r["task"]: r for f in ["live-repeat.jsonl", "eg-long.jsonl"] for r in load(DATA / "tensor" / f)}
    short = checked(FOLDER / "short.jsonl", [11, 3, 0, 7], ["X", "Y"], refs)
    coding = checked(FOLDER / "coding.jsonl", [11, 3, 7], ["intervals"], refs)
    report(short, "XY")
    for task in ("X", "Y"):
        report([r for r in short if r["task"] == task], task)
    report(coding, "coding")


if __name__ == "__main__":
    main()
