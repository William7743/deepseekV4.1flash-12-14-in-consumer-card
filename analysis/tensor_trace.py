"""Reconstruct tensor timing tables from the compressed operator traces."""

import argparse
import csv
import gzip
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "measurements" / "tensor"
STEP_FIELDS = (
    "profile",
    "step",
    "routed_us",
    "query_b_us",
    "output_ab_us",
    "shared_us",
    "router_us",
    "attention_us",
    "other_us",
    "draft_us",
    "aux_us",
)
ROUTER_FIELDS = (
    "profile",
    "step",
    "blocks",
    "gpu_pairs",
    "total_pairs",
    "wall_us",
    "last_barrier_us",
    "finish_us",
    "before_finish_us",
)


def graphs(lines):
    """Yield (node count, operation rows), checking trace syntax and order."""
    count = None
    ops = []
    previous = -1
    for line_number, line in enumerate(lines, 1):
        fields = line.split()
        if not fields:
            raise ValueError(f"line {line_number}: empty line")
        try:
            if fields[0] == "G":
                if len(fields) != 2 or int(fields[1]) <= 0:
                    raise ValueError("invalid graph header")
                if count is not None:
                    yield count, ops
                count, ops, previous = int(fields[1]), [], -1
                continue
            if count is None or len(fields) != 7:
                raise ValueError("expected seven operation fields after a graph header")
            index, pairs, wall, barrier, finish = (
                int(fields[i]) for i in (0, 3, 4, 5, 6)
            )
            if not previous < index < count or min(pairs, wall, barrier, finish) < 0:
                raise ValueError("invalid index or negative timing/count")
            previous = index
            ops.append((fields[1], fields[2], pairs, wall, barrier, finish))
        except ValueError as error:
            raise ValueError(f"line {line_number}: {error}") from error
    if count is not None:
        yield count, ops


def category(kind, weight):
    if kind == "MUL_MAT_ID":
        return "routed_us"
    if kind == "MUL_MAT" and ".attn_q_b.weight" in weight:
        return "query_b_us"
    if kind == "MUL_MAT" and any(
        x in weight for x in (".attn_output_a.weight", ".attn_output_b.weight")
    ):
        return "output_ab_us"
    if "_shexp." in weight:
        return "shared_us"
    if ".ffn_gate_inp." in weight:
        return "router_us"
    if kind == "FLASH_ATTN_EXT":
        return "attention_us"
    return "other_us"


def reconstruct(lines, profile):
    stream = iter(graphs(lines))
    steps, routers = [], []
    for step in range(1, 14):
        group = []
        for expected in (382, 4993, 25):
            try:
                count, ops = next(stream)
            except StopIteration as error:
                raise ValueError(f"{profile}: missing graph at step {step}") from error
            if count != expected or not ops:
                raise ValueError(
                    f"{profile}: step {step} expected nonempty G {expected}"
                )
            group.append(ops)
        row = dict.fromkeys(STEP_FIELDS[2:], 0)
        row.update(profile=profile, step=step)
        row["draft_us"] = sum(op[3] for op in group[0])
        row["aux_us"] = sum(op[3] for op in group[2])
        routed = []
        for kind, weight, pairs, wall, barrier, finish in group[1]:
            row[category(kind, weight)] += wall
            if kind == "MUL_MAT_ID":
                routed.append((pairs, wall, barrier, finish))
        wall = sum(op[1] for op in routed)
        barrier = sum(op[2] for op in routed)
        finish = sum(op[3] for op in routed)
        before = wall - barrier - finish
        pairs = sum(op[0] for op in routed)
        if not routed or before < 0 or pairs > 2160:
            raise ValueError(f"{profile}: invalid routed totals at step {step}")
        steps.append(row)
        routers.append(
            dict(
                profile=profile,
                step=step,
                blocks=len(routed),
                gpu_pairs=pairs,
                total_pairs=2160,
                wall_us=wall,
                last_barrier_us=barrier,
                finish_us=finish,
                before_finish_us=before,
            )
        )
    if next(stream, None) is not None:
        raise ValueError(f"{profile}: unexpected extra graph")
    return steps, routers


def read_table(path, fields):
    result = {}
    with path.open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(fields):
            raise ValueError(f"{path}: unexpected columns")
        for line_number, row in enumerate(reader, 2):
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("wrong field count")
                converted = {
                    key: value if key == "profile" else int(value)
                    for key, value in row.items()
                }
                if any(
                    value < 0 for key, value in converted.items() if key != "profile"
                ):
                    raise ValueError("negative value")
                key = converted["profile"], converted["step"]
                if key in result:
                    raise ValueError("duplicate profile/step")
                result[key] = converted
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    return result


def check_table(path, fields, expected):
    actual = read_table(path, fields)
    wanted = {(row["profile"], row["step"]): row for row in expected}
    if actual.keys() != wanted.keys():
        raise ValueError(
            f"{path}: missing {wanted.keys() - actual.keys()}, extra {actual.keys() - wanted.keys()}"
        )
    for key, row in wanted.items():
        for field in fields:
            if actual[key][field] != row[field]:
                raise ValueError(
                    f"{path}: {key} {field}: CSV {actual[key][field]} != trace {row[field]}"
                )


def audit(base=BASE):
    paths = sorted((base / "operator-traces").glob("*.txt.gz"))
    if len(paths) != 7:
        raise ValueError(f"expected 7 trace files, found {len(paths)}")
    steps, routers = [], []
    for path in paths:
        profile = path.name.removesuffix(".txt.gz")
        with gzip.open(path, "rt", encoding="utf8") as stream:
            s, r = reconstruct(stream, profile)
        steps.extend(s)
        routers.extend(r)
    check_table(base / "steps.csv", STEP_FIELDS, steps)
    check_table(base / "router.csv", ROUTER_FIELDS, routers)
    return len(paths), len(steps), len(routers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", type=Path, default=BASE, help="tensor measurements directory"
    )
    args = parser.parse_args()
    try:
        profiles, steps, routers = audit(args.base)
    except (ValueError, OSError, EOFError) as error:
        parser.exit(1, f"Audit failed: {error}\n")
    print(
        f"Verified {profiles} profiles, {steps} steps.csv rows and {routers} router.csv rows"
    )


if __name__ == "__main__":
    main()
