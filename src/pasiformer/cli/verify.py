"""Run the verification driver."""

from __future__ import annotations

import argparse
import json

from pasiformer.audit.checks import REPO_ROOT
from pasiformer.audit.verify import run_verification


def main() -> int:
    parser = argparse.ArgumentParser(description="execute the release verification checks")
    parser.add_argument("--root", default=str(REPO_ROOT))
    parser.add_argument("--cohort", default=None)
    parser.add_argument("--probe-links", action="store_true")
    arguments = parser.parse_args()
    report = run_verification(arguments.root, arguments.cohort, arguments.probe_links)
    print(json.dumps(report["counts"], sort_keys=True))
    print(report["code_status"], report["manuscript_status"], report["overall_status"])
    return 0 if report["code_status"] != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
