#!/usr/bin/env python3
"""Re-evaluate one archived measurement run offline, printing a JSON report."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from half_linac.src.apps.emit_measure.paired_study.legacy import audit_legacy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_legacy(args.archive), allow_nan=False, indent=2))
