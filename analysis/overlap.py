"""Aggregate layer-local read/compute overlap without emitting timestamps."""

import argparse
import bisect
import csv
import struct
import sys
from dataclasses import dataclass

HEADER = struct.Struct("<7Q")
PAIR = struct.Struct("<2Q")
FIELDS = (
    "phase",
    "trial",
    "workload",
    "index",
    "mode",
    "records",
    "preads",
    "chunks",
    "layer_ns",
    "read_ns",
    "compute_ns",
    "intersection_ns",
    "stream_ns",
)
PHASES = {"begin", "learn", "off1", "on1", "on2", "off2"}
WORKLOADS = {"C", "L", "d01", "d05", "d09"}


@dataclass
class Window:
    phase: str
    trial: str
    workload: str
    index: str
    start: int
    stop: int
    mode: str = ""
    records: int = 0
    preads: int = 0
    chunks: int = 0
    layer_ns: int = 0
    read_ns: int = 0
    compute_ns: int = 0
    intersection_ns: int = 0
    stream_ns: int = 0


def unsigned(value):
    if not value.isascii() or not value.isdecimal():
        raise ValueError("expected unsigned decimal integer")
    return int(value)


def read_windows(handle):
    windows = []
    for line in handle:
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 6 or parts[0] not in PHASES or parts[2] not in WORKLOADS:
            raise ValueError("invalid window fields")
        phase, trial, workload, index, start, stop = parts
        unsigned(trial)
        unsigned(index)
        start, stop = unsigned(start), unsigned(stop)
        if start > stop:
            raise ValueError("reversed window")
        windows.append(
            Window(phase, trial, workload, index, start, stop, stream_ns=stop - start)
        )
    ordered = sorted(windows, key=lambda w: w.start)
    if any(a.stop >= b.start for a, b in zip(ordered, ordered[1:])):
        raise ValueError("overlapping windows")
    return windows, ordered


def merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if start == end:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def duration(intervals):
    return sum(end - start for start, end in intervals)


def intersection_duration(left, right):
    i = j = total = 0
    while i < len(left) and j < len(right):
        a, b = left[i], right[j]
        total += max(0, min(a[1], b[1]) - max(a[0], b[0]))
        if a[1] <= b[1]:
            i += 1
        else:
            j += 1
    return total


def read_intervals(handle, count, begin, end):
    intervals = []
    for _ in range(count):
        raw = handle.read(PAIR.size)
        if len(raw) != PAIR.size:
            raise ValueError("truncated interval")
        start, stop = PAIR.unpack(raw)
        if not begin <= start <= stop <= end:
            raise ValueError("interval outside layer or reversed")
        intervals.append((start, stop))
    return merge(intervals)


def aggregate(handle, ordered):
    starts = [w.start for w in ordered]
    previous_end = None
    while True:
        raw = handle.read(HEADER.size)
        if not raw:
            break
        if len(raw) != HEADER.size:
            raise ValueError("truncated header")
        begin, end, layer, nt, nr, nc, mode = HEADER.unpack(raw)
        if begin > end or (previous_end is not None and begin < previous_end):
            raise ValueError("reversed or overlapping layer records")
        if layer >= 40 or not 1 <= nt <= 6 or mode not in (0, 1):
            raise ValueError("invalid layer header")
        previous_end = end
        reads = read_intervals(handle, nr, begin, end)
        compute = read_intervals(handle, nc, begin, end)
        pos = bisect.bisect_right(starts, begin) - 1
        if pos < 0 or end > ordered[pos].stop:
            continue
        window = ordered[pos]
        name = ("barrier", "early")[mode]
        if window.mode and window.mode != name:
            raise ValueError("mixed modes within window")
        window.mode = name
        window.records += 1
        window.preads += nr
        window.chunks += nc
        window.layer_ns += end - begin
        window.read_ns += duration(reads)
        window.compute_ns += duration(compute)
        window.intersection_ns += intersection_duration(reads, compute)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline")
    parser.add_argument("windows")
    args = parser.parse_args()
    try:
        with open(args.windows, encoding="ascii") as handle:
            windows, ordered = read_windows(handle)
        with open(args.timeline, "rb") as handle:
            aggregate(handle, ordered)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    for window in windows:
        writer.writerow(getattr(window, field) for field in FIELDS)


if __name__ == "__main__":
    main()
