"""Read-only preflight for a Magnitude service which already indexes the same GGUF.

No model is added or loaded. Export only a small allowlist of device and
assessment fields. The first GPU/ICD must be isolated by the operator.
"""

import argparse
from datetime import date
import json
from pathlib import Path
import re
import subprocess

EXPECTED = 298_014_272_672


def summarize(hw, catalog, vk, version, today):
    matches = [
        m
        for m in catalog["models"]
        if m.get("storageBytes") == EXPECTED
        and m.get("presentation", {}).get("variantLabel") == "Q2_K_S"
    ]
    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one 298,014,272,672-byte Q2_K_S installation"
        )
    record = matches[0]
    state = record["servingState"]
    if state.get("_tag") != "Assessed":
        raise ValueError("Assessment incomplete. Wait for the model scan to finish.")
    m = state["metadata"]
    if m["architecture"] != "deepseek41" or m["storageBytes"] != EXPECTED:
        raise ValueError("Unexpected model architecture or size")
    assessment = state["assessment"]

    def prop(name):
        values = set(re.findall(r"^\s*" + re.escape(name) + r"\s*=\s*(.+)$", vk, re.M))
        if len(values) != 1:
            raise ValueError(
                "Select a single GPU and a single driver before comparing " + name
            )
        return values.pop()

    metadata = {
        k: m[k]
        for k in (
            "format",
            "architecture",
            "quantization",
            "quantizationName",
            "storageBytes",
            "maximumContextLength",
        )
    }
    reasons = {
        k: assessment[k]
        for k in ("_tag", "totalRequiredBytes", "deficitBytes")
        if k in assessment
    }
    for k in ("profile", "shortfall"):
        if isinstance(assessment.get(k), dict) and "contextLength" in assessment[k]:
            reasons[k] = dict(contextLength=assessment[k]["contextLength"])
    timestamps = [
        int(s) for s in re.findall(r"^\s*timestampValidBits\s*=\s*(\d+)", vk, re.M)
    ]
    if len(timestamps) != 1:
        raise ValueError(
            "This probe is specific to a single queue family. Inspect the other queues manually."
        )
    return dict(
        date=today,
        cli=version,
        driver=prop("driverName"),
        api=prop("apiVersion"),
        group_shared_bytes=int(prop("maxComputeSharedMemorySize")),
        timestamp_bits=timestamps[0],
        buffer_int64_atomics=prop("shaderBufferInt64Atomics") == "true",
        extensions={
            k: k in vk
            for k in ("VK_EXT_memory_budget", "VK_KHR_workgroup_memory_explicit_layout")
        },
        gpu_error=hw["hardware"].get("gpuUnusedReason"),
        model=record["presentation"]["displayName"],
        variant="Q2_K_S",
        metadata=metadata,
        assessment=reasons,
        host_limit_bytes=hw["hardware"]["totalSystemMemoryBytes"],
        inference_timed=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    def read(*command):
        return subprocess.check_output(command, timeout=60, encoding="utf8")

    x = summarize(
        json.loads(read("magnitude", "hardware", "--json")),
        json.loads(read("magnitude", "models", "list", "--all", "--json")),
        read("vulkaninfo"),
        read("magnitude", "--version").strip(),
        date.today().isoformat(),
    )
    with args.out.open("x", encoding="utf8") as f:
        print(json.dumps(x, indent=2, allow_nan=False), file=f)
    print(x["variant"], x["assessment"]["_tag"], x["gpu_error"])


if __name__ == "__main__":
    main()
