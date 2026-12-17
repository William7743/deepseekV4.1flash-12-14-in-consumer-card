"""Select diagnostic DSpark width, placement and KV settings between idle requests."""

import os
from pathlib import Path
import tempfile

from continuation import main

WIDE_GRAPH = 1 << 16
WIDE_PAIR = 1 << 17


def plan(label):
    """Return a draft cap and a graph control word. The model never sees the label."""
    controls = {
        "base": (2, 127),
        "tail": (2, 383),
        "shadow": (2, 511),
        "check": (2, 255),
        "plain": (2, 0),
    }
    for width in (2, 3, 4, 5):
        for cap in (54, 67, 78):
            for name, flags in (
                ("base", 0),
                ("graph", WIDE_GRAPH),
                ("pair", WIDE_PAIR),
                ("both", WIDE_GRAPH | WIDE_PAIR),
            ):
                controls[f"w{width}p{cap}{name}"] = width, 127 | (cap << 9) | flags
    if label not in controls:
        raise ValueError(f"Unknown experiment label {label!r}")
    return controls[label]


def select(path, label, epoch):
    width, mask = plan(label)
    if not path or path.name != "control" or type(epoch) is not int or epoch < 1:
        raise ValueError("Use a private lab control file")
    settings = [(path.with_name("choice"), f"{width}\n"), (path, f"{mask} 0 {epoch}\n")]
    if any(
        p.is_symlink()
        or not p.is_file()
        or (hasattr(os, "getuid") and p.stat().st_uid != os.getuid())
        for p, _ in settings
    ):
        raise ValueError(
            "Expected two regular lab controls owned by the current Linux user"
        )
    for p, data in settings:
        with tempfile.NamedTemporaryFile(
            "w", encoding="ascii", dir=p.parent, delete=False
        ) as f:
            f.write(data)
        Path(f.name).replace(p)


if __name__ == "__main__":
    main(choose_mode=select)
