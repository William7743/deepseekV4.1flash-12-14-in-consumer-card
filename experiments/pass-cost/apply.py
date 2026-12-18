"""Apply one checked source overlay in a fresh checkout or staging tree."""
from pathlib import Path
import argparse
import hashlib
import shutil
import subprocess


HERE=Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def apply(src, profile):
    src=Path(src).resolve(strict=True)
    stack=profile in ("s4000","s4000-as-tested")
    if stack:
        graph=src/"src/models/deepseek41.cpp"
        if not graph.is_file() or b'std::getenv("S4_CONTINUATION")' not in graph.read_bytes():
            raise ValueError("expected the continuation score selection from the public stack")
    expected={}
    for name in ["layout", "server"]+(["q2"] if stack else []):
        for line in (HERE/(name+".txt")).read_text().splitlines():
            key,before,after=line.split()
            if stack and key=="common/common.cpp":
                # The previous confidence patch already added E49_ROLLBACK.
                if digest(src/key)!=after:
                    raise ValueError("apply the previous confidence patch first")
                continue
            expected.setdefault(key,{})[before]=after

    files=[]
    for key,versions in expected.items():
        file=src/key
        if src not in file.resolve().parents or file.is_symlink():
            raise ValueError(key)
        old = digest(file) if file.is_file() else "new"
        if old not in versions:
            raise ValueError(f"unexpected base {key} sha256={old}, use a fresh LF checkout")
        if old=="new":
            if file.exists() or digest(HERE/file.name)!=versions[old]:
                raise ValueError("unexpected helper "+key)
        files.append((file,old,versions[old]))
    patches=["layout.patch"]+(["server-s4000.patch","q2.patch"] if stack else
                              ["server.patch","checkpoints.patch"])
    args=["git","-c","core.autocrlf=false","apply","--no-index"]
    paths=[str(HERE/p) for p in patches]
    subprocess.run(args+["--check"]+paths,cwd=src,check=True)
    subprocess.run(args+paths,cwd=src,check=True)
    for f,old,after in files:
        if old=="new":
            with (HERE/f.name).open("rb") as i, f.open("xb") as out:
                shutil.copyfileobj(i,out)
        if digest(f)!=after:
            raise ValueError("patched digest mismatch "+f.name)
    if profile=="s4000-as-tested":
        # Historical reproduction only. Restore the single older guard in
        # the measured overlay, never in the default public build.
        body=graph.read_bytes()
        guard=b'std::getenv("S4_CONTINUATION")'
        if body.count(guard)!=1:
            raise ValueError("unexpected score selector")
        legacy=body.replace(guard,b'std::getenv("S4_I17_CANDIDATES")')
        if hashlib.sha256(legacy).hexdigest()!="633027d8ee1f3a1f76de7157993d55138bb3057ca651412f55e60546aad09943":
            raise ValueError("historical source digest mismatch")
        graph.write_bytes(legacy)
    print(f"Verified {len(files)} files for {profile}")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tree",type=Path)
    cli.add_argument("--profile",choices=("cpu","s4000","s4000-as-tested"),default="cpu")
    flags=cli.parse_args()
    apply(flags.tree,flags.profile)
