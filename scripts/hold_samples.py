"""Watch memory counters for one known server in the current Linux cgroup."""
import argparse
import csv
from pathlib import Path
import time

COLUMNS = ("s", "locked_kib", "rss_kib", "anonymous_kib", "file_kib", "pagetable_kib",
           "container_bytes", "unevictable_bytes", "oom_kills")
KEYS = ("VmLck", "VmRSS", "RssAnon", "RssFile", "VmPTE")


def sample(proc, cgroup):
    status = {r.split(":")[0]: int(r.split()[1]) for r in (proc / "status").read_text().splitlines()
              if r.split(":")[0] in KEYS}
    memory = dict(r.split() for r in (cgroup / "memory.stat").read_text().splitlines())
    events = dict(r.split() for r in (cgroup / "memory.events").read_text().splitlines())
    return (*(status[key] for key in KEYS), int((cgroup / "memory.current").read_text()),
            int(memory["unevictable"]), int(events["oom_kill"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=1150)
    args = parser.parse_args()
    proc = Path("/proc") / str(args.pid)
    cgroup = Path("/sys/fs/cgroup")
    if args.pid < 1 or not proc.is_dir() or args.seconds <= 0 or args.stop_file.exists():
        parser.error("need a live process, positive time limit and a new stop file")
    identity = (proc / "stat").read_text().rsplit(")", 1)[1].split()[19]
    start = time.monotonic()
    with args.out.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(COLUMNS)
        while time.monotonic() - start < args.seconds:
            if (proc / "stat").read_text().rsplit(")", 1)[1].split()[19] != identity:
                raise RuntimeError("the server changed during monitoring")
            writer.writerow((int(time.monotonic() - start), *sample(proc, cgroup)))
            out.flush()
            if args.stop_file.exists():
                break
            time.sleep(1.5)


if __name__ == "__main__":
    main()
