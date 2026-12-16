"""Reuse one AIPerf 0.15.0 benchmark ID for a local paired replay only."""

import json
import re
import sys
from importlib.metadata import version
from pathlib import Path


def main():
    if version("aiperf") != "0.15.0":
        raise SystemExit("This diagnostic wrapper is specific to AIPerf 0.15.0")
    if len(sys.argv) < 3 or sys.argv[2] != "profile":
        raise SystemExit("Usage: pin_run.py REFERENCE_EXPORT.json profile [flags]")
    reference = Path(sys.argv.pop(1))
    experiment = json.loads(reference.read_text(encoding="utf-8"))["benchmark_id"]
    if not isinstance(experiment, str) or not re.fullmatch("[0-9a-f]{12}", experiment):
        raise SystemExit("Expected a single-run AIPerf ID")
    from aiperf import cli_runner
    from aiperf.cli import app

    make_run = cli_runner._make_benchmark_run

    def paired(config, **options):
        if Path(config.artifacts.dir).resolve() == reference.parent.resolve():
            raise ValueError("Select a new output directory for the paired run")
        if options.get("benchmark_id") is not None:
            raise ValueError("Use only with the single-run CLI")
        options["benchmark_id"] = experiment
        print(
            "Reusing the reference benchmark ID for the cache-bust marker", flush=True
        )
        return make_run(config, **options)

    cli_runner._make_benchmark_run = paired
    sys.argv[0] = "aiperf"
    return app()


if __name__ == "__main__":
    sys.exit(main())
