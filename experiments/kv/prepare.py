"""Build a private copy of the S4000 KV experiment without replacing a running service."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def checked(args, cwd=None, **kwargs):
    subprocess.run([str(x) for x in args], cwd=cwd, check=True, **kwargs)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lab", type=Path, default=here.parents[1], help="S4000 lab checkout"
    )
    parser.add_argument(
        "--upstream",
        type=Path,
        required=True,
        help="llama.cpp Git checkout with the pinned revision available",
    )
    parser.add_argument(
        "--work", type=Path, required=True, help="New directory on the Linux build host"
    )
    parser.add_argument("--variant", choices=["index", "overlap"], default="overlap")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    lab = args.lab.resolve(strict=True)
    work = args.work.resolve()
    source = args.upstream.resolve(strict=True)
    rev = "1f073164f92910765f9d4bbb1813af7b911f0d12"
    manifest = json.loads(
        (lab / "measurements/tensor/engram-manifest.json").read_text(encoding="utf-8")
    )
    if len(manifest) != 37:
        raise ValueError("Wrong base manifest")
    bundle = {}
    for k, digest in manifest.items():
        name = Path(k)
        if name.is_absolute() or ".." in name.parts:
            raise ValueError("Unexpected file in manifest")
        data = (lab / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(
                f"Base source mismatch for {name}, expected revision 97a6cce"
            )
        bundle[k] = data
    os.umask(0o077)
    work.mkdir(parents=True, exist_ok=False)
    tensors = work / "tensor"
    for k, data in bundle.items():
        p = work / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    llama = work / "llama.cpp"
    checked(
        ["git", "clone", "--quiet", "--no-checkout", "--no-hardlinks", source, llama]
    )
    checked(["git", "checkout", "--quiet", "--detach", rev], cwd=llama)
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=llama, text=True
        ).strip()
        != rev
    ):
        raise RuntimeError("Invalid llama.cpp revision")
    checked(
        [
            "patch",
            "-p1",
            "--batch",
            "--fuzz=0",
            "-i",
            here / f"{args.variant}-plugin.patch",
        ],
        cwd=work,
    )
    shutil.copyfile(here / "kv-qk.cuh", tensors / "kv-qk.cuh")
    shutil.copyfile(here / f"{args.variant}-pool.cuh", tensors / "kv-pool.cuh")
    sequence = sorted((work / "patches").glob("000*.patch"))
    sequence += [
        work / n
        for n in [
            "hybrid/cpu.patch",
            "hybrid/lifetime.patch",
            "tensor/cpu.patch",
            "tensor/paging.patch",
            "tensor/engram.patch",
            "tensor/lean.patch",
        ]
    ]
    sequence.append(here / f"{args.variant}-host.patch")
    for patch in sequence:
        checked(["git", "apply", "--check", patch], cwd=llama)
        checked(["git", "apply", patch], cwd=llama)
    cpu = llama / "ggml/src/ggml-cpu"
    for k in (
        "hybrid/s4-loader.h",
        "hybrid/s4-hc.h",
        "tensor/s4-hybrid.h",
        "tensor/s4-paging.h",
        "tensor/s4-many.h",
    ):
        shutil.copyfile(work / k, cpu / Path(k).name)
    (work / "variant").write_text(args.variant + "\n")
    if args.prepare_only:
        return
    env = os.environ.copy()
    musa = Path(env.get("MUSA_HOME", "/usr/local/musa"))
    env["PATH"] = str(musa / "bin") + ":" + env["PATH"]
    env["LD_LIBRARY_PATH"] = str(musa / "lib") + ":" + env.get("LD_LIBRARY_PATH", "")
    env["MUSA_HOME"] = str(musa)
    build = work / "build-tensor"
    checked(
        [
            "cmake",
            "-S",
            llama,
            "-B",
            build,
            "-G",
            "Ninja",
            "-DGGML_NATIVE=ON",
            "-DGGML_MUSA=ON",
            "-DMUSA_ARCHITECTURES=22",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DLLAMA_BUILD_SERVER=ON",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_UI=OFF",
            "-DLLAMA_USE_PREBUILT_UI=OFF",
            "-DLLAMA_OPENSSL=OFF",
            "-DLLAMA_BUILD_COMMIT=" + rev[:10],
        ],
        env=env,
    )
    checked(
        [
            "cmake",
            "--build",
            build,
            "--target",
            "llama-server",
            "-j",
            env.get("JOBS", "8"),
        ],
        env=env,
    )
    checked(["bash", tensors / "compile.sh"], env=env)
    checked(["bash", tensors / "check.sh"], env=env)
    env["LD_LIBRARY_PATH"] = str(build / "bin") + ":" + env["LD_LIBRARY_PATH"]
    exe = work / "qk-shapes"
    checked(
        [
            "mcc",
            "-O3",
            "-Od3",
            "-std=c++17",
            "-x",
            "musa",
            "-mtgpu",
            "--cuda-gpu-arch=mp_22",
            "-I" + str(musa / "include"),
            "-L" + str(musa / "lib"),
            "-L" + str(build / "bin"),
            here / "check-scores.mu",
            "-lmusart",
            "-lggml-cpu",
            "-o",
            exe,
        ],
        env=env,
    )
    output = subprocess.check_output([exe], env=env, text=True)
    print(output, end="")
    cases = [row for row in output.splitlines() if row.startswith("N")]
    if len(cases) != 24 or any("mismatch=0/" not in row for row in cases):
        raise RuntimeError("Device score comparison failed")


if __name__ == "__main__":
    main()
