"""Regenerate exact CPU benchmark controls from this repository's pinned patches."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def sha(body):
    return hashlib.sha256(body).hexdigest()


def prepare(directory):
    directory.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch)
        key = "ggml/src/ggml-cpu/s4-many.h"
        source = out / key
        source.parent.mkdir(parents=True)
        source.write_bytes((ROOT/"tensor/s4-many.h").read_text(encoding="utf-8").encode())
        for patch in ("experiments/decode/decode.patch", "experiments/first-use/runtime.patch"):
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--no-index",
                            "--include=" + key, str(ROOT/patch)], cwd=out, check=True)
        if sha(source.read_bytes()) != "2574ff0099798bef7385acf9ad5a81575e119ddb6fd40913c84dc2043842f2f4":
            raise ValueError("Q2 control digest")
        (directory/"s4-many.h").write_bytes(source.read_bytes())

    patch = (ROOT/"patches/0003-streaming-itl.patch").read_text(encoding="utf-8").splitlines()
    start = next(i for i, s in enumerate(patch) if s.startswith("+static inline") and "s4_multi16(" in s)
    end = patch.index("+}", start)
    body = "\n".join(a[1:] for a in patch[start:end+1]) + "\n"
    if sha(body.encode()) != "94036ddad3f76a6c979eb2b69c4ab48ab09d613344829c1a9e69114d4bfd3d1a":
        raise ValueError("Q8 control digest")
    header = """#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <immintrin.h>
typedef struct { uint16_t d; int8_t qs[32]; } block_q8_0;
#define GGML_CPU_FP16_TO_FP32 _cvtsh_ss
"""
    (directory/"pc-dense-control.h").write_bytes((header+body).encode())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    prepare(cli.parse_args().directory)
