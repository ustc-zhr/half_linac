#!/usr/bin/env python3
"""Run one synthetic paired-study arm or verify an existing R1 archive offline."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from half_linac.src.apps.emit_measure.paired_study.r1_demo import demo
from half_linac.src.apps.emit_measure.paired_study.r1_report import replay_arm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", choices=("E", "C"), help="synthetic signals and artificial clock")
    mode.add_argument("--replay", action="store_true", help="verify a sealed R1 attempt")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = demo(args.demo, args.directory) if args.demo else replay_arm(args.directory)
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
