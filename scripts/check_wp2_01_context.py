#!/usr/bin/env python3
"""Resolve candidate WP2-01 context fields from MachineProfile without opening PVs."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from repo_bootstrap import ensure_repo_import_path

ensure_repo_import_path(__file__)

from half_linac.src.shared.machine_profile.loader import load_profile
from half_linac.src.shared.machine_profile.resolver import resolve_channel
from scripts.check_wp2_01_contract import CONTRACT, load_json


def resolve_context(template):
    if (template["schema"], template["machine"], template["control_backend"]) != (
        "half_wp2_01_context_contract_v1", "half", "real"
    ):
        raise ValueError("Expected the HALF WP2-01 Real context contract")
    profile = load_profile(template["machine"])
    seen_keys, seen_pvs = set(), set()
    resolved_groups = {}
    for name, group in template["groups"].items():
        if ("by_kind" in group) == ("channels" in group):
            raise ValueError(f"Group {name} needs exactly one channel selector")
        if "by_kind" in group:
            selection = group["by_kind"]
            logical = selection["logical_channel"]
            keys = [f"{element.id}/{logical}" for element in profile.elements if element.kind == selection["kind"]]
        else:
            keys = group["channels"]
        if not keys:
            raise ValueError(f"Group {name} selected no candidate channels")
        resolved = []
        for key in keys:
            element, logical = key.split("/", 1)
            pv = resolve_channel(profile, element, logical, template["control_backend"])
            if key in seen_keys or pv in seen_pvs:
                raise ValueError(f"Duplicate candidate mapping for {key}")
            seen_keys.add(key)
            seen_pvs.add(pv)
            resolved.append({"key": key, "pv_name": pv})
        resolved_groups[name] = {**group, "resolved": resolved}
    return {**template, "groups": resolved_groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", nargs="?", type=Path, default=CONTRACT / "context.template.json")
    args = parser.parse_args()
    try:
        result = resolve_context(load_json(args.template))
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"WP2-01 context: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
