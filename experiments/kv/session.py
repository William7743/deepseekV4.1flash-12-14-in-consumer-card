"""Single-user prefix replay against an isolated llama.cpp service.
Run with a dedicated one-slot server and a private slot-save directory.
"""

from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import re
import requests


arg = argparse.ArgumentParser()
arg.add_argument("--run", type=Path, required=True)
arg.add_argument("--source-dir", type=Path, required=True)
arg.add_argument("--levels", default="128,512,2048,4096")
arg.add_argument("--pairs", type=int, default=2)
arg.add_argument("--port", type=int, default=18082)
arg.add_argument("--outputs", type=int, default=32)
arg.add_argument("--label", default="conversation")
arg.add_argument("--order", default="012,210")
arg.add_argument("--skip-prewarm", action="store_true")
arg.add_argument("--plain", action="store_true")
arg.add_argument("--begin", type=int, default=0)
arg.add_argument("--reuse", type=Path)
arg.add_argument("--experiment", default="first")
arg.add_argument("--heads", type=int, default=32)
arg.add_argument(
    "--check-heads",
    type=int,
    default=64,
    help="Run the shadow check at the selected width",
)
arg.add_argument("--restore-only", action="store_true")
arg.add_argument("--sequence", action="store_true")
arg.add_argument("--modes", default="")
arg.add_argument("--base-epoch", type=int, default=3000000)
args = arg.parse_args()
if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,49}", args.label) or not re.fullmatch(
    r"[a-zA-Z][a-zA-Z0-9_-]{0,49}", args.experiment
):
    arg.error("Use short alphanumeric run labels")
if args.heads not in range(4, 65, 4) or args.pairs < 1 or not 2 <= args.outputs <= 512:
    arg.error("Invalid head count, output limit or pair count")
os.umask(0o077)
if args.check_heads not in range(4, 65, 4):
    arg.error("Choose 4..64 check heads in steps of 4")
for code in args.modes.split(",") if args.modes else []:
    m, h = map(int, code.split("/"))
    if m not in (0, 1, 2) or h not in range(4, 65, 4):
        arg.error("Wrong comparison setting")
if not re.fullmatch(r"[012]+(,[012]+)*", args.order):
    arg.error("Use an order such as 012,210")
d = args.run
pid = int((d / "pid").read_text())
url = f"http://127.0.0.1:{args.port}"
s = requests.Session()
s.trust_env = False
start = time.monotonic()
log = d / "srv.log"


def say(*a):
    print(round(time.monotonic() - start, 1), *a, flush=True)


def post(p, body, timeout=560):
    r = s.post(url + p, json=body, timeout=(5, timeout))
    r.raise_for_status()
    return r.json()


def get(p):
    r = s.get(url + p, timeout=(5, 10))
    r.raise_for_status()
    return r.json()


def idle():
    v = get("/slots")
    if len(v) != 1 or v[0]["is_processing"]:
        raise RuntimeError("busy or wrong slot count")


def io():
    return int(
        Path(f"/proc/{pid}/io").read_text().split("read_bytes: ")[1].splitlines()[0]
    )


def jsonl(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def compact(a):
    return json.dumps(
        a, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


model = get("/v1/models")["data"][0]["id"]
if model != "DeepSeek-V4.1-Flash-1214-Q2_K_S":
    raise ValueError("Wrong model")
if get("/props")["total_slots"] != 1:
    raise ValueError("Dedicated single slot required")


def ids(messages):
    text = post(
        "/apply-template",
        {"messages": messages, "chat_template_kwargs": {"thinking": False}},
    )["prompt"]
    return post("/tokenize", dict(content=text, add_special=False, parse_special=True))[
        "tokens"
    ]


def slot(op, filename):
    idle()
    return post(
        "/slots/0?action=" + op, dict(filename=filename) if op != "erase" else {}
    )


def restore(filename, length):
    slot("erase", "")
    st = slot("restore", filename)
    if st["n_restored"] != length:
        raise ValueError((st["n_restored"], length))


def mode(m, e, h=32):
    idle()
    t = d / "mode.next"
    t.write_text(f"{m} {e} {h}\n")
    t.replace(d / "control")


def measure(messages, which, epoch, level, pair, n, heads=32):
    body = dict(
        model=model,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=args.outputs,
        seed=42,
        temperature=0.0,
        cache_prompt=True,
        chat_template_kwargs={"thinking": False},
    )
    mode(which, epoch, heads)
    offset = log.stat().st_size if log.exists() else 0
    wall = time.monotonic
    text = []
    times = []
    usage = None
    timing = {}
    done = False
    finish = None
    mid = None
    before = io()
    t0 = wall()
    with s.post(
        url + "/v1/chat/completions", json=body, stream=True, timeout=(5, 310)
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(chunk_size=1):
            if not line.startswith(b"data:"):
                continue
            pl = line.split(b":", 1)[1].strip()
            if pl == b"[DONE]":
                done = True
                break
            x = json.loads(pl)
            if x.get("timings"):
                timing = x["timings"]
            if x.get("usage"):
                usage = x["usage"]
            for c in x.get("choices", []):
                if c.get("finish_reason"):
                    finish = c["finish_reason"]
                v = c.get("delta", {}).get("content")
                if v:
                    times.append(wall() - t0)
                    if mid is None:
                        mid = io()
                    text.append(v)
        if done:
            for _ in resp.iter_content(chunk_size=4096):
                pass
    after = io()
    if not (done and usage and len(times) > 1):
        raise ValueError("incomplete stream")
    content = "".join(text)
    out = usage["completion_tokens"]
    plen = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    # Some replies terminate with an invisible stop token. Do not silently
    # assign per-token timings to those or to combined text chunks.
    if out != len(times) or out != args.outputs or plen != n:
        raise ValueError(
            (
                "expected input/output, observed input/output/events",
                n,
                args.outputs,
                plen,
                out,
                len(times),
                finish,
            )
        )
    if cached < plen - 36:
        raise ValueError(("prefix miss", cached, plen))
    with log.open("rb") as f:
        f.seek(offset)
        info = f.read().decode("utf8", "replace")
    starts = [line for line in info.splitlines() if line.startswith("KVBEGIN ")]
    stats = [
        {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
        for line in info.splitlines()
        if line.startswith("KVPOOL sample ") and f"epoch={epoch} " in line
    ]
    if which and (
        not stats or stats[-1].get("refused") or stats[-1].get("mode") != which
    ):
        raise ValueError(("device execution missing", epoch, which, starts, stats[-1:]))
    if (
        not which
        and not args.plain
        and (not starts or f"mode={which} " not in starts[-1])
    ):
        raise ValueError(("host path not confirmed", epoch, starts))
    rec = dict(
        level=level,
        pair=pair,
        heads=heads,
        mode={
            0: "host",
            1: "dynamic",
            2: "spare",
            3: "check",
            4: "hybrid",
            5: "smart",
        }.get(which, "other"),
        epoch=epoch,
        prompt_tokens=plen,
        cached_tokens=cached,
        completion_tokens=out,
        input_sha256=sha(compact(body)),
        output_sha256=sha(content.encode()),
        timestamps_relative_s=times,
        read_decode_bytes=after - mid,
        read_prompt_bytes=mid - before,
        draft_tokens=timing["draft_n"],
        accepted=timing["draft_n_accepted"],
        trigger=starts[-1] if starts else None,
        counters=stats[-1] if stats else None,
    )
    itl = 1000 * (times[-1] - times[0]) / (out - 1)
    say(
        "L",
        level,
        "pair",
        pair,
        rec["mode"],
        "tokens",
        plen,
        cached,
        out,
        "ttft",
        round(times[0], 3),
        "ITL",
        round(itl, 3),
        "tok/s",
        round(1000 / itl, 2),
        "readMB",
        round((after - mid) / 1e6, 2),
        "sha",
        rec["output_sha256"][:11],
        "draft",
        rec["accepted"],
        rec["draft_tokens"],
        "pool",
        str(stats[-1] if stats else "-")[:340],
    )
    return rec, content


def make_prompt(history, level, source, turn):
    def wrapper(snippet):
        prefix = (
            "Review this Python benchmark one section at a time.\n"
            if not history
            else "Here is the next section for our review.\n"
        )
        task = "\nExplain this section and suggest two concrete tests. Write around 150 words in plain ASCII English."
        return history + [{"role": "user", "content": prefix + "\n" + snippet + task}]

    lo, hi = 0, min(len(source), level * 7)
    best = None
    while lo <= hi:
        m = (lo + hi) // 2
        sample = wrapper(source[:m])
        toks = ids(sample)
        if len(toks) <= level:
            best = (sample, toks, m)
            lo = m + 1
        else:
            hi = m - 1
    if not best:
        raise ValueError("level too short for chat history")
    return best


def prepare(msg, toks, level, stamp):
    mode(0, stamp)
    idle()
    count = len(toks) - 8
    t = time.monotonic()
    q = post(
        "/completion",
        dict(
            prompt=toks[:count],
            id_slot=0,
            n_predict=1,
            cache_prompt=True,
            stream=False,
            temperature=0.0,
            seed=42,
        ),
    )
    fn = f"s4kv-{args.label}-{level}.bin"
    v = slot("save", fn)
    say(
        "Saved",
        fn,
        "tokens",
        v["n_saved"],
        "bytes",
        v["n_written"],
        "reused",
        q.get("timings", {}).get("cache_n"),
        "seconds",
        round(time.monotonic() - t, 2),
    )
    if v["n_saved"] != count:
        raise ValueError(("snapshot length", v["n_saved"], count))
    return fn, count


def main():
    levels = list(map(int, args.levels.split(",")))
    source = "\n\n".join(
        (args.source_dir / name).read_text(encoding="utf8")
        for name in (
            "bench.py",
            "extended.py",
            "heldout.py",
            "compare_agentx.py",
            "pin_run.py",
        )
    )
    source = source.encode("ascii", errors="replace").decode("ascii")
    corpus = source
    history = []
    orders = [[int(c) for c in g] for g in args.order.split(",")]
    target = d / (args.label + ".jsonl")
    if target.exists():
        raise ValueError("Choose a new run label")
    for j, level in enumerate(levels):
        incoming = d / f"{args.label}-{level}.private.json"
        reusefile = (
            (args.reuse / f"{args.experiment}-{level}.private.json")
            if args.reuse
            else None
        )
        reusekv = (
            (args.reuse / f"s4kv-{args.experiment}-{level}.bin") if args.reuse else None
        )
        if reusefile and reusefile.exists() and reusekv.exists():
            state = json.load(open(reusefile))
            msg = state["msg"]
            toks = state["toks"]
            take = state["take"]
            if not incoming.exists():
                incoming.write_bytes(reusefile.read_bytes())
            if ids(msg) != toks:
                raise ValueError("Tokenizer or chat template has changed")
        elif incoming.exists():
            state = json.load(open(incoming))
            msg = state["msg"]
            toks = state["toks"]
            take = state["take"]
        else:
            msg, toks, take = make_prompt(history, level, source, j)
            with incoming.open("x") as f:
                json.dump(dict(msg=msg, toks=toks, take=take), f)
        if level < args.begin:
            if not reusekv or not reusekv.exists():
                raise ValueError("Earlier checkpoint missing")
            source = source[take:]
            if len(source) < 50000:
                source += "\n\n" + corpus
            continue
        n = len(toks)
        say("Preparing", level, "prompt tokens", n)
        e = args.base_epoch + level * 100
        if reusekv and reusekv.exists() and reusefile.exists():
            fn = f"s4kv-{args.label}-{level}.bin"
            if not (d / fn).exists():
                os.link(reusekv, d / fn)
            if not (d / fn).samefile(reusekv):
                raise ValueError("Different snapshot already exists")
            saved = n - 8
        else:
            if args.restore_only:
                raise ValueError("Requested saved prefix not present")
            fn, saved = prepare(msg, toks, level, e)
        expected = None
        sample = None
        for group in range(args.pairs + 1):
            arr = (
                ([3, 0] if not args.skip_prewarm else [3])
                if not group
                else orders[(group - 1) % len(orders)]
            )
            tests = [(m, args.heads if m != 3 else args.check_heads) for m in arr]
            if group > 0 and args.modes:
                tests = [tuple(map(int, p.split("/"))) for p in args.modes.split(",")]
                if group % 2 == 0:
                    tests.reverse()
            if args.sequence:
                tests = [(1, args.heads)] if group else []
            if args.plain:
                tests = [(0, 0)]
            for m, h in tests:
                restore(fn, saved)
                e += 1
                r, content = measure(msg, m, e, level, group, n, h)
                jsonl(target, r)
                if reusekv and reusekv.exists():
                    rawfile = args.reuse / f"{args.experiment}.jsonl"
                    if rawfile.exists():
                        v = next(
                            a
                            for a in map(json.loads, rawfile.read_text().splitlines())
                            if a["level"] == level
                        )
                        for key in (
                            "input_sha256",
                            "output_sha256",
                            "prompt_tokens",
                            "cached_tokens",
                            "completion_tokens",
                        ):
                            if v[key] != r[key]:
                                raise ValueError(("Reference mismatch", level, key))
                if expected is None:
                    expected = r["output_sha256"]
                    sample = content
                if expected != r["output_sha256"]:
                    raise ValueError(("output drift", level, group, m))
        history = msg + [dict(role="assistant", content=sample)]
        source = source[take:]
        if len(source) < 50000:
            source += "\n\n" + corpus
        say("Completed", level, "confirmed output", expected[:16])
    say("Complete", get("/health"))


if __name__ == "__main__":
    main()
