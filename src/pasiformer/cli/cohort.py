"""Validate and summarise a harmonised cohort table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pasiformer.corpus.sources import benchmark_sources, probe_sources
from pasiformer.corpus.splits import region_image_total, session_region_shape
from pasiformer.corpus.table import read_cohort


def main() -> int:
    parser = argparse.ArgumentParser(description="validate a cohort table")
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--output", default=None)
    arguments = parser.parse_args()
    table = read_cohort(arguments.cohort)
    summary = table.summarise()
    summary["session_region_shape"] = session_region_shape(table)
    summary["region_images"] = region_image_total(table)
    summary["source_registry"] = [source.key for source in benchmark_sources()]
    summary["probe_registry"] = [source.key for source in probe_sources()]
    text = json.dumps(summary, indent=2, sort_keys=True)
    if arguments.output is None:
        print(text)
    else:
        Path(arguments.output).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
