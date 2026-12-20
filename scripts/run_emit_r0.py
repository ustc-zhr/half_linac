#!/usr/bin/env python3
"""Run an offline synthetic R0 study or verify and summarize a sealed R0 journal."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from half_linac.src.apps.emit_measure.paired_study.r0 import run_r0
from half_linac.src.apps.emit_measure.paired_study.r0_demo import DemoMachine, demo_plan
from half_linac.src.apps.emit_measure.paired_study.r0_report import save_preview, save_report, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", type=Path, help="new synthetic output directory")
    mode.add_argument("--replay", type=Path, help="read an existing R0 journal without modifying it")
    args = parser.parse_args()
    if args.demo:
        machine = DemoMachine()
        run_r0(machine, demo_plan(), args.demo)
        summary = save_report(args.demo)
        save_preview(args.demo, machine.shape)
    else:
        summary = summarize(args.replay)
        saved = args.replay / "summary.json"
        if saved.exists() and json.loads(saved.read_bytes()) != summary:
            raise ValueError("Saved report differs from journal replay")
    print(json.dumps(summary, allow_nan=False, indent=2))
    return 0 if summary["outcome"]["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
