from dataclasses import fields
import unittest

from scripts.check_wp2_01_context import resolve_context
from scripts.check_wp2_01_contract import CONTRACT, load_json
from half_linac.src.shared.machine_state import SnapshotEntry


class TestWP201Context(unittest.TestCase):
    def setUp(self):
        self.template = load_json(CONTRACT / "context.template.json")

    def test_candidate_fields_resolve_from_machine_profile(self):
        groups = resolve_context(self.template)["groups"]
        expected = {
            "image_exposure": "PRF06/exposure_time",
            "scanned_readback": "QT02/K1_total",
            "energy_settings": "LINAC_ENERGY/setpoint",
            "segment_energy_references": "L02_ENERGY/energy",
            "bpm_orbit": "BPM20/x",
            "bpm_signal": "BPM21/sum",
            "bunch_charge": "ICT02/charge",
            "corrector_readbacks": "XC21/current_readback",
        }
        for group, key in expected.items():
            with self.subTest(group=group):
                matches = [row for row in groups[group]["resolved"] if row["key"] == key]
                self.assertEqual(len(matches), 1)
                self.assertTrue(matches[0]["pv_name"])

    def test_contract_keeps_site_confirmations_and_screen_state_pending(self):
        resolved = resolve_context(self.template)
        self.assertEqual(resolved["status"], "pending_site_confirmation")
        self.assertTrue(all(value is None for value in resolved["site_confirmations"].values()))
        self.assertTrue(all(group["source_unit_confirmation"] is None for group in resolved["groups"].values()))
        self.assertIsNone(resolved["unmapped"]["screen_state"]["pv_name"])
        self.assertFalse(resolved["archive"]["same_bunch_confirmed"])
        self.assertLessEqual(set(resolved["archive"]["scalar_fields"]), {field.name for field in fields(SnapshotEntry)})

    def test_duplicate_mapping_is_rejected(self):
        self.template["groups"]["image_exposure"]["channels"].append("QT02/K1_total")
        with self.assertRaisesRegex(ValueError, "Duplicate candidate mapping"):
            resolve_context(self.template)


if __name__ == "__main__":
    unittest.main()
