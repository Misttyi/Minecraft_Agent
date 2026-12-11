import importlib.util
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from mc_rl.macros import MACRO_INDEX
from mc_rl.phase0_v2_data import digest
from mc_rl.skill_agent import Dispatch
from mc_rl.survival_manager import CONFIG
import test_adaptation

SCRIPT = Path(__file__).resolve().parents[4] / "scripts/phase0_v2.py"
spec = importlib.util.spec_from_file_location("phase0_release", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ReleaseTests(TestCase):
    def test_relabel_pins_current_frame_and_never_fills_gaps(self):
        visible = np.zeros((64,64,3),dtype=np.uint8)
        row = dict(pov_sha256=digest(visible.tobytes()), macro="attack",
                   original_tag="teacher_only", decision="admit")
        self.assertTrue(audit.reviewed(row, visible, MACRO_INDEX["attack"], "teacher_only"))
        self.assertFalse(audit.reviewed(dict(row, decision="uncertain"),
                                        visible, MACRO_INDEX["attack"], "teacher_only"))
        self.assertFalse(audit.reviewed(None, visible, MACRO_INDEX["attack"], "teacher_only"))
        with self.assertRaises(ValueError):
            audit.reviewed(row, visible+1, MACRO_INDEX["attack"], "teacher_only")
        self.assertEqual(list(audit.runs_of([13, 14, 18])), [[13,14], [18]])

    def test_frozen_training_pairs_do_not_enable_online_routes(self):
        if not (audit.DATA / "package_manifest.json").is_file():
            self.skipTest("run build first")
        released = audit.read_json(audit.REPORT / "dispatch.json")
        self.assertTrue(released["training_pairs"])
        self.assertTrue(any(p["skill_id"] == "hunting" and p["train_rows"]
                            for p in released["training_pairs"]))
        self.assertFalse(Dispatch.load().supported)
        self.assertEqual(Dispatch.load().hunt_support(8608), (False, set()))

    def test_current_dusk_has_priority_over_continuing_hunt(self):
        reference = test_adaptation.RuleTests()
        with patch.dict(CONFIG, enable_hunt_find=True, hunt_until=12000):
            start, at_dusk = reference.drive([{}, {}], start=10799)
        self.assertEqual(start[0].phase_id, "find")
        self.assertNotEqual(at_dusk[0].skill_id, "hunting")
        self.assertEqual(audit.hunt_bin(10008, {"sun":.4,"sky":1,"light":11}), "dusk")
        self.assertEqual(audit.hunt_bin(10008, {"sun":.4,"sky":1,"light":12}), "cutoff_before_dusk")
