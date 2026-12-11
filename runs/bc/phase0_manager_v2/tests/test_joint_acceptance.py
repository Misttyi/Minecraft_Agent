import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

SCRIPT = Path(__file__).resolve().parents[4] / "scripts/phase0_v2.py"
module_spec = importlib.util.spec_from_file_location("phase0_audit", SCRIPT)
audit = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(audit)


class SupplementIndexTests(unittest.TestCase):
    def test_world_conflict_and_overlap_fail_closed(self):
        ep = dict(episode_id="ep", seed=720199, world_id="minerl:720199", split="train",
                  task="survive_day", completed_actions=3, source="source.npz",
                  replay="trace.json", source_sha256="a" * 64)
        w = dict(ep, path="candidate.npz", start=0, stop=2, eligibility="candidate", setup=False)
        with TemporaryDirectory() as work:
            root = Path(work)
            for name, records in (("episodes", [ep]), ("collection_plan", [ep]), ("windows", [w])):
                (root / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in records))
            (root / "train.txt").write_text(w["path"] + "\n")
            (root / "validation.txt").write_text("")
            self.assertEqual(len(audit.supplement_index(root, {}, set())[1]), 1)
            with self.assertRaisesRegex(ValueError, "world identity"):
                audit.supplement_index(root, {ep["seed"]: "validation"}, set())
            with self.assertRaisesRegex(ValueError, "world identity"):
                audit.supplement_index(root, {}, {ep["seed"]})
            with (root / "windows.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(w, start=1, stop=3, path="other.npz")) + "\n")
            with self.assertRaisesRegex(ValueError, "overlapping"):
                audit.supplement_index(root, {}, set())
