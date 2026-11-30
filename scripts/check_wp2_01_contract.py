#!/usr/bin/env python3
"""Check the offline WP2-01 protocol and sample manifest without opening evidence files."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError


CONTRACT = Path(__file__).resolve().parents[1] / "docs/DT/wp2_01"
OFFSETS = {
    "calibration": {Fraction(i, 3) for i in range(-3, 4)},
    "validation": {Fraction(i, 6) for i in (-5, -3, -1, 1, 3, 5)},
}


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _finite_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite JSON number: {value}")
    return number


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_keys,
                      parse_float=_finite_number, parse_constant=_finite_number)


def protocol_digest(protocol):
    payload = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _validate_schema(filename, document):
    schema = load_json(CONTRACT / filename)
    try:
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(document)
    except ValidationError as exc:
        location = "/".join(map(str, exc.absolute_path)) or "root"
        raise ValueError(f"{filename} at {location}: {exc.message}") from exc


def validate_contract(protocol, manifest):
    _validate_schema("protocol.schema.json", protocol)
    _validate_schema("sample-manifest.schema.json", manifest)

    checksum = protocol_digest(protocol)
    if protocol["protocol_sha256"] != checksum:
        raise ValueError("Protocol SHA-256 does not match its content")
    if manifest["protocol_version"] != protocol["protocol_version"]:
        raise ValueError("Manifest protocol version does not match the protocol")
    if manifest["protocol_sha256"] != checksum:
        raise ValueError("Manifest protocol SHA-256 does not match the protocol")

    points = {}
    offsets = {group: set() for group in OFFSETS}
    for point in protocol["scan"]["points"]:
        point_id, group = point["point_id"], point["group"]
        if point_id in points:
            raise ValueError(f"Duplicate protocol point ID: {point_id}")
        points[point_id] = group
        u = point["u"]
        offsets[group].add(Fraction(int(u["numerator"]), int(u["denominator"])))
    if offsets != OFFSETS:
        raise ValueError("Protocol offsets differ from the 7 calibration and 6 validation points")
    order = protocol["scan"]["execution_order"]
    if order is not None and set(order) != points.keys():
        raise ValueError("Execution order must use the 13 registered point IDs")

    sample_ids, sampled_points = set(), set()
    for sample in manifest["samples"]:
        sample_id, point_id = sample["sample_id"], sample["point_id"]
        if sample_id in sample_ids:
            raise ValueError(f"Duplicate sample ID: {sample_id}")
        if point_id not in points:
            raise ValueError(f"Unknown protocol point ID: {point_id}")
        if sample["group"] != points[point_id]:
            raise ValueError(f"Sample {sample_id} group does not match protocol point {point_id}")
        if point_id in sampled_points:
            raise ValueError(f"Duplicate sampled point ID: {point_id}")
        sample_ids.add(sample_id)
        sampled_points.add(point_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        protocol, manifest = load_json(args.protocol), load_json(args.manifest)
        validate_contract(protocol, manifest)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"WP2-01: {exc}\n")
    print(f"WP2-01 contract valid: {protocol['protocol_version']}, {len(manifest['samples'])} samples")


if __name__ == "__main__":
    main()
