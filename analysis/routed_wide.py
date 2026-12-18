"""Report each exploratory period. Never rank unlike outputs as speedups."""
import argparse
import json
from pathlib import Path

from routed_flow import DATA, MATCH, cycle_budget, metrics, require, validate


def compare_wide(data, group):
    def period(arm, phase):
        tag = f"v{group}x{arm}"
        f = Path(data) / tag / f"{phase}.jsonl"
        rows = [json.loads(s) for s in f.read_text(encoding="utf8").splitlines()]
        return validate(rows, tag, phase, group, cap=5 if arm == "wide" else 4)

    def equal_fields(a, b, names):
        return [k for k in names if a[k] != b[k]]

    differences = []
    for phase in ("learn", "exposure"):
        left, right = period("base", phase), period("wide", phase)
        for a, b in zip(left, right):
            if a["workload"] == "L":
                fields = MATCH + ("draft_tokens", "accepted")
            else:
                fields = MATCH
            bad = equal_fields(a, b, fields)
            if bad:
                differences.append([phase, a["trial"], a["index"], bad])

    origin, trial = left[0], right[0]
    details = metrics([trial])
    match = not differences
    return {
        "case": trial["workload"], "comparable": match,
        "differences": differences, "prompt_tokens": trial["prompt_tokens"],
        "output_tokens": trial["completion_tokens"],
        "proposed": trial["draft_tokens"], "accepted": trial["accepted"],
        "cycle_budget": cycle_budget(trial, 5),
        "wide": details,
        "ratio_to_control": (details["median_decode_tokens_s"] /
                             metrics([origin])["median_decode_tokens_s"] if match else None),
        "matched_at_31": match and details["median_decode_tokens_s"] >= 31,
        "return_s": right[-1]["through_body_ns"] / 1e9,
    }


def audit(data=DATA):
    plan = json.loads((Path(data) / "frozen45.json").read_text(encoding="utf8"))
    runs = plan["exploration"]["runs"]
    require([s["tag"] for s in runs] == ["v4xwide", "v3xwide", "v2xwide", "v1xwide"],
            "exploratory schedule mismatch")
    rows = [compare_wide(data, i) for i in range(1, 5)]
    return {"eligible_for_release": False, "cases": rows,
            "matched": sum(row["comparable"] for row in rows),
            "matched_at_31": sum(row["matched_at_31"] for row in rows)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DATA)
    print(json.dumps(audit(cli.parse_args().data), indent=2, allow_nan=False))
