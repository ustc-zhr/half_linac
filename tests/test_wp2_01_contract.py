import unittest

from jsonschema import Draft202012Validator

from scripts.check_wp2_01_contract import CONTRACT, load_json, protocol_digest, validate_contract


class TestWP201Contract(unittest.TestCase):
    def setUp(self):
        self.protocol = load_json(CONTRACT / "protocol.json")
        self.manifest = load_json(CONTRACT / "examples/synthetic/sample-manifest.json")

    def test_schemas_and_shipped_manifests(self):
        for name in ("protocol.schema.json", "sample-manifest.schema.json"):
            Draft202012Validator.check_schema(load_json(CONTRACT / name))
        validate_contract(self.protocol, self.manifest)
        validate_contract(self.protocol, load_json(CONTRACT / "sample-manifest.template.json"))

    def test_sample_capture_order_does_not_change_group_membership(self):
        self.manifest["samples"].reverse()
        validate_contract(self.protocol, self.manifest)

    def test_raw_frame_reference_requires_a_time_zone(self):
        frame = {
            "frame_id": "synthetic-C04-01",
            "screen": "PRF06",
            "source_at": None,
            "received_at": "2026-11-26T12:00:00+08:00",
            "exposure_s": 0.01,
            "raw_image": {"path": "images/raw/synthetic-C04-01.npy", "sha256": "a" * 64},
        }
        self.manifest["samples"][0]["frames"].append(frame)
        validate_contract(self.protocol, self.manifest)
        frame["received_at"] = "2026-11-26T12:00:00"
        with self.assertRaisesRegex(ValueError, "frames/0/received_at"):
            validate_contract(self.protocol, self.manifest)

    def test_duplicate_sample_id_at_distinct_points_is_rejected(self):
        first, second = self.manifest["samples"]
        second["sample_id"] = first["sample_id"]
        with self.assertRaisesRegex(ValueError, "Duplicate sample ID"):
            validate_contract(self.protocol, self.manifest)

    def test_duplicate_point_at_distinct_samples_is_rejected(self):
        first, second = self.manifest["samples"]
        second.update(point_id=first["point_id"], group=first["group"])
        with self.assertRaisesRegex(ValueError, "Duplicate sampled point ID"):
            validate_contract(self.protocol, self.manifest)

    def test_unknown_point_id_is_rejected(self):
        self.manifest["samples"][0]["point_id"] = "C99"
        with self.assertRaisesRegex(ValueError, "Unknown protocol point ID"):
            validate_contract(self.protocol, self.manifest)

    def test_group_must_match_registered_point(self):
        self.manifest["samples"][1]["group"] = "calibration"
        with self.assertRaisesRegex(ValueError, "group does not match protocol point V03"):
            validate_contract(self.protocol, self.manifest)

    def test_manifest_rejects_other_protocol_hash(self):
        self.manifest["protocol_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Manifest protocol SHA-256"):
            validate_contract(self.protocol, self.manifest)

    def test_manifest_rejects_other_protocol_version(self):
        self.manifest["protocol_version"] = "1.0.1-draft"
        with self.assertRaisesRegex(ValueError, "Manifest protocol version"):
            validate_contract(self.protocol, self.manifest)

    def test_matching_declared_hashes_do_not_hide_modified_protocol(self):
        self.protocol["scan"]["half_width_k1_m2"] = 0.25
        with self.assertRaisesRegex(ValueError, "Protocol SHA-256 does not match its content"):
            validate_contract(self.protocol, self.manifest)

    def test_rehashing_cannot_change_registered_group_offsets(self):
        points = self.protocol["scan"]["points"]
        points[0]["group"], points[1]["group"] = points[1]["group"], points[0]["group"]
        self.protocol["protocol_sha256"] = self.manifest["protocol_sha256"] = protocol_digest(self.protocol)
        with self.assertRaisesRegex(ValueError, "Protocol offsets differ"):
            validate_contract(self.protocol, self.manifest)


if __name__ == "__main__":
    unittest.main()
