"""Validate the storage diagnostics and integrity receipts. No GPU required."""
import csv
import hashlib
import json

from async_experts import DATA
from routed_flow import require


def checked(data=DATA):
    plan_file = data / "frozen52.json"
    plan = json.loads(plan_file.read_text(encoding="utf8"))
    check = json.loads((data / "verify-io52.json").read_text(encoding="utf8"))
    require(hashlib.sha256(plan_file.read_bytes().replace(b"\r\n", b"\n")).hexdigest() ==
            check["verified_plan"], "plan digest")
    order = check["periods"]
    require([x["tag"] for x in order] == [x["tag"] for x in plan["runs"]]
            and check["distinct_period_servers"] == 8, "missing periods")
    require(check["session_exact"] and check["saved_tokens"] == 132270 and
            check["original_profile_restored"], "restoration check")
    times = check["elapsed_seconds"]
    require(0 < times["j"] + times["k"] <= times["total_wall_s"] <= 1200,
            "budget check")
    io_rows = []
    for r in order:
        require(r["clean"] and r["restores"] == r["draft_restores"] ==
                plan["warmup_pairs"] + 1, "checkpoint count")
        io = r["io"]
        events = (data / r["tag"] / "events.txt").read_text(encoding="utf8")
        if r["tag"].endswith("base"):
            require(not io and "S52 posted=" not in events, "control path")
            continue
        require(io["issued"] == io["completed"] > 0 and
                io["read_errors"] == io["refused"] == 0, "incomplete asynchronous read")
        require(1104 <= io["frames"] <= 1536, "cache extent")
        require(f"S51 frames={io['frames']} base=1104 max=1536" in events, "cache sidecar")
        require(f"S52 posted={io['issued']} done={io['completed']} errors=0 refused=0" in events,
                "completion sidecar")
        io_rows.append(io)
    with (data / "micro" / "check52.csv").open(encoding="utf8", newline="") as f:
        trials = list(csv.DictReader(f))
    require(len(trials) == 15 and int(trials[-1]["completed"]) == 155
            and int(trials[-1]["submit_fallbacks"]) == int(trials[-1]["short_reads"]) == 1,
            "missing fault injection")
    with (data / "micro" / "sim51.csv").open(encoding="utf8", newline="") as f:
        samples = list(csv.DictReader(f))
    misses = {}
    for cap, policy in ((368, 0), (368, 11), (512, 11)):
        batch = [s for s in samples if (int(s["capacity"]), int(s["policy"])) == (cap, policy)]
        require(len(batch) == len({s["case"] for s in batch}) == 9, "simulation coverage")
        misses[f"{cap}/{policy}"] = sum(int(s["reads"]) for s in batch)
    return dict(verified_periods=len(order), verified_restores=sum(r["restores"] for r in order),
                issued=sum(r["issued"] for r in io_rows),
                completed=sum(r["completed"] for r in io_rows),
                completion_batches=sum(r["completion_batches"] for r in io_rows),
                frames=[r["frames"] for r in io_rows], simulated_triplet_misses=misses,
                seconds=times)


if __name__ == "__main__":
    print(json.dumps(checked(), indent=2))
