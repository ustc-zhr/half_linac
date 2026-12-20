#!/usr/bin/env python3
"""Offline HALF paired study. Synthetic execution, review and verified CSV export."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from half_linac.src.apps.emit_measure.paired_study.pair_demo import demo_pair
from half_linac.src.apps.emit_measure.paired_study.pair_report import export_pairs, replay_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gui", action="store_true", help="open the offline pair console")
    mode.add_argument("--demo", choices=("EC", "CE"), help="run one synthetic pair in a new directory")
    mode.add_argument("--replay", action="store_true", help="audit one pair without modifying it")
    mode.add_argument("--export", type=Path, metavar="CSV", help="audit and compare one or more pairs")
    parser.add_argument("directories", nargs="*", type=Path)
    args = parser.parse_args()
    if args.gui:
        if args.directories:
            parser.error("--gui takes no directory")
        from half_linac.src.apps.emit_measure.paired_study.pair_gui import launch
        return launch()
    if not args.directories or (not args.export and len(args.directories) != 1):
        parser.error("Specify one directory, or one or more for export")
    if args.export:
        result = export_pairs(args.directories, args.export)
    elif args.demo:
        result = demo_pair(args.demo, args.directories[0])
    else:
        result = replay_pair(args.directories[0])
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
    return 0 if args.export or result["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
