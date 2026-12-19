"""Validate the raw Rattle output and install in a private spec-policy source copy."""
import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED = "9197249e259edd73e641b597ef9fad80b3bf8eb10756bed4aa5760bcd3745d7c"


def check_table(data):
    if len(data) != 121 * 1001:
        raise ValueError("truncated or excess data")
    for i, cell in enumerate(data):
        row, reach = divmod(i, 1001)
        n = (40 + row) * reach
        # Independent certificate of ceiling. No division or rounding here.
        if not (1000 * (cell - 1) < n <= 1000 * cell and cell <= 160):
            raise ValueError(f"bad cell {i}")
    return hashlib.sha256(data).hexdigest()


def header(data):
    sha = check_table(data)
    lines = [f"// Rattle output SHA-256 {sha}", "static constexpr unsigned char surcharge74[] = {"]
    for i in range(0, len(data), 32):
        lines.append(",".join(map(str, data[i:i+32])) + ",")
    return ("\n".join(lines) + "\n};\n").encode("ascii")


def install(src, data, *, fixture=False):
    src = Path(src)
    unit = src / "speculative.cpp"
    if src.is_symlink() or unit.is_symlink() or not unit.is_file():
        raise ValueError("use a private copy")
    if not fixture and hashlib.sha256(unit.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("unexpected speculative.cpp, apply the pinned spec-policy first")
    unit_text = unit.read_text(encoding="utf8")
    preamble = '#include "schedule73.h"'
    anchor = "                n_emit53=m.decision.width;"
    if (unit_text.count(preamble) != 1 or unit_text.count(anchor) != 1
            or '#include "rattle74.h"' in unit_text):
        raise ValueError("expected one original dispatch site")
    unit_text = unit_text.replace(preamble, preamble + '\n#include "rattle74.h"')
    unit_text = unit_text.replace(anchor, """                static const int rule74 = sp73::enabled("S74_TWO") ? 2 :
                    sp73::enabled("S74_GATE") ? 1 : 0;
                if(m.mode==1)rt74::apply(m.decision,m.online,scores?prob:nullptr,
                                         n_block_tokens,rule74,m.trace);
""" + anchor)
    blobs = {"threshold74.inc": header(data), "rattle74.h": (HERE/"rattle74.h").read_bytes()}
    for name in blobs:
        if (src/name).exists() or (src/name).is_symlink():
            raise FileExistsError(name)
    for name, body in blobs.items():
        (src/name).write_bytes(body)
    tmp = src / "speculative74.cpp.part"
    with tmp.open("xb") as out:
        out.write(unit_text.encode("utf8"))
    tmp.replace(unit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("binary", type=Path)
    cli.add_argument("--common", type=Path)
    cli.add_argument("--fixture", action="store_true", help="unpublished tiny CPU model build")
    args = cli.parse_args()
    raw = args.binary.read_bytes()
    print(f"cells={len(raw)} sha256={check_table(raw)}")
    if args.common:
        install(args.common, raw, fixture=args.fixture)
