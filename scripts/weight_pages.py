"""Measure aggregate hot-page changes on local, read-only 1214 GGUF mappings.

Keep the packed page maps in private scratch space. The two CSV files are
sufficient for the published comparison. Sampling is outside the timed calls.
"""
import argparse
import csv
import ctypes
import mmap
import os
from pathlib import Path
import sys
import zlib
from collections import Counter

PAGE = 4096
COLS = ("file", "before_mb", "after_mb", "new_mb", "gone_mb")


def model_files(directory, draft):
    for index in range(1, 7):
        files = list(directory.glob(f"*1214-Q2_K_S-{index:05d}-of-00006.gguf"))
        if len(files) != 1:
            raise ValueError("expected one 1214 Q2_K_S file per shard")
        yield f"target-{index}", files[0]
    yield "draft", draft


def snapshot(files, dest):
    if not sys.platform.startswith("linux") or os.sysconf("SC_PAGE_SIZE") != PAGE:
        raise ValueError("requires Linux with 4096-byte pages")
    mincore = ctypes.CDLL(None, use_errno=True).mincore
    mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    mincore.restype = ctypes.c_int
    block = 1 << 20
    buf = ctypes.create_string_buffer(block)
    dest.mkdir(mode=0o700)
    for label, source in files:
        with (source.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as view,
              (dest / label).open("xb") as out):
            ptr = ctypes.addressof(ctypes.c_char.from_buffer(view))
            compressor = zlib.compressobj(1)
            for offset in range(0, len(view), block * PAGE):
                size = min(len(view) - offset, block * PAGE)
                if mincore(ptr + offset, size, buf):
                    code = ctypes.get_errno()
                    raise OSError(code, os.strerror(code))
                out.write(compressor.compress(buf[:(size + PAGE - 1) // PAGE]))
            out.write(compressor.flush())


def compare(files, left, right, dest):
    import numpy as np
    from gguf import GGUFReader

    def load(path):
        return np.frombuffer(zlib.decompress(path.read_bytes()), dtype=np.uint8) & 1

    def mb(pages):
        return round(int(pages) * PAGE / 1e6, 2)

    totals = Counter()
    dest.mkdir(mode=0o700)
    with (dest / "page-changes.csv").open("x", newline="") as out:
        rows = csv.writer(out, lineterminator="\n")
        rows.writerow(COLS)
        for label, source in files:
            before, after = load(left / label), load(right / label)
            if len(before) != len(after) or len(before) != (source.stat().st_size + PAGE - 1) // PAGE:
                raise ValueError("different page counts")
            new, gone = after & (1 - before), before & (1 - after)
            rows.writerow([label, *(mb(x.sum()) for x in (before, after, new, gone))])
            if not new.any():
                continue
            # A boundary page can touch two adjacent tensors. Do not sum
            # tensor attribution as if these were distinct physical reads.
            for tensor in GGUFReader(str(source), "r").tensors:
                name = tensor.name.split(".", 2)[-1] if tensor.name.startswith("blk.") else tensor.name
                lo = tensor.data_offset // PAGE
                hi = (tensor.data_offset + tensor.n_bytes + PAGE - 1) // PAGE
                added = int(new[lo:hi].sum())
                if added:
                    totals[label, name] += added
    with (dest / "tensor-changes.csv").open("x", newline="") as out:
        rows = csv.writer(out, lineterminator="\n")
        rows.writerow(("file", "tensor_group", "new_mb"))
        for (label, name), count in totals.most_common():
            rows.writerow([label, name, mb(count)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-directory", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    os.umask(0o077)
    files = list(model_files(args.model_directory, args.draft))
    if args.compare:
        compare(files, *args.compare, args.out)
    else:
        snapshot(files, args.out)


if __name__ == "__main__":
    main()
