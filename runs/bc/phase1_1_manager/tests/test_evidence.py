"""Check that report claims can be traced to frozen observations and native actions."""

from collections import Counter
import gzip
import json
import unittest

import numpy as np

from mc_rl.macros import MACRO_INDEX
from mc_rl.phase0_v2_data import file_sha
from mc_rl.skill_bc import read_json
from scripts.phase1_1_manager import CHECKPOINT, REQUIRED_TRACE, RUN, WEIGHTS

RECIPE_EFFECTS = {
    "craft_planks": ("craft", "planks", "planks"),
    "craft_stick": ("craft", "stick", "stick"),
    "craft_table": ("craft", "crafting_table", "crafting_table"),
    "craft_pickaxe": ("nearbyCraft", "wooden_pickaxe", "wooden_pickaxe"),
    "craft_sword": ("nearbyCraft", "wooden_sword", "wooden_sword"),
}


def read_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


class EvidenceTests(unittest.TestCase):
    def test_old_replay_uses_five_real_worlds(self):
        replay = read_json(RUN / "replay.json")
        self.assertEqual(replay["status"], "dispatch_only")
        self.assertEqual(len(replay["worlds"]), 5)
        self.assertEqual(sum(w.get("legal_planks", 0) for w in replay["worlds"]), 1352)
        self.assertEqual(sum(w.get("old_gather_or_navigation", 0) for w in replay["worlds"]), 978)
        self.assertEqual(sum(w.get("old_crafting", 0) for w in replay["worlds"]), 0)
        self.assertEqual(len(replay["windows"]), 3)
        for row in replay["windows"]:
            self.assertTrue(row["course_mask"][MACRO_INDEX["craft_planks"]])
            self.assertEqual(row["new_requested"]["reason"], "recipe_craft_planks")

    def test_mock_and_collected_real_evidence(self):
        self.assertEqual(file_sha(WEIGHTS), CHECKPOINT)
        lock = file_sha(RUN / "lock.json")
        receipts = [path for path in sorted((RUN / "eval").glob("*/*.launch.json"))
                    if read_json(path)["status"] not in ("launching", "running")]
        self.assertTrue(any(path.parent.name == "mock" for path in receipts))
        for receipt in receipts:
            with self.subTest(receipt=receipt.name):
                self.check_episode(receipt, lock)

    def check_episode(self, receipt, lock):
        report = read_json(receipt.with_name(receipt.name.replace(".launch", "")))
        stats = read_json(receipt)
        self.assertEqual(stats["lock_sha256"], lock)
        self.assertEqual(report["lock_sha256"], lock)
        self.assertEqual(stats["macro_decisions"], report["macro_decisions"])
        self.assertEqual(stats["game_ticks"], report["game_ticks"])
        stem = receipt.name.split(".")[0]
        raw_steps = read_lines(receipt.with_name(stem + ".steps.jsonl.gz"))
        rows = read_lines(receipt.with_name(stem + ".macros.jsonl.gz"))
        self.assertEqual(len(raw_steps), stats["game_ticks"])
        self.assertEqual(len(rows), report["complete_after_states"])
        self.assertEqual(Counter(str(step["raw_food"]) for step in raw_steps), report["food_observations"])
        self.assertTrue(all(step["raw_food"] == step["wrapper_food"] for step in raw_steps))
        self.assertEqual([step["tick"] for step in raw_steps], list(range(stats["game_ticks"])))
        with np.load(receipt.with_name(stem + ".pov.npz"), allow_pickle=False) as frames:
            self.assertEqual(frames["pov"].dtype, np.uint8)
            self.assertEqual(frames["pov"].shape, (len(rows) + 1, 64, 64, 3))
            ticks = frames["ticks"]
            for index, row in enumerate(rows):
                self.assertEqual(row["macro_step"], index)
                self.assertTrue(set(REQUIRED_TRACE) <= row.keys())
                self.assertEqual(row["pov"]["index"], index)
                self.assertEqual(row["pov_after"]["index"], index + 1)
                self.assertEqual(row["tick_before"], ticks[index])
                self.assertEqual(row["tick_after"], ticks[index + 1])
                self.assertGreater(ticks[index + 1], ticks[index])
                steps = raw_steps[row["tick_before"]:row["tick_after"]]
                self.assertTrue(all(step["macro"] == index for step in steps))
                if row["tick_before"]:
                    self.assertEqual(row["state"]["food"], raw_steps[row["tick_before"] - 1]["raw_food"])
                self.assertEqual(row["state_after"]["food"], steps[-1]["raw_food"])
                mask, effective = row["course_mask"], row["effective_mask"]
                self.assertEqual((len(mask), len(effective)), (33, 33))
                self.assertTrue(all(c or not e for c, e in zip(mask, effective)))
                action = row["action"]
                self.assertTrue(effective[MACRO_INDEX[action]])
                if action in RECIPE_EFFECTS and row["progress"] is True and row["recipe_opportunity"] == action:
                    native, value, item = RECIPE_EFFECTS[action]
                    self.assertTrue(any(step["native"][native] == value for step in steps))
                    self.assertGreater(row["state_after"][item], row["state"][item])
                if action == "place_table" and row["evidence_after"]["placement_consumed"] is True:
                    self.assertTrue(any(step["native"]["place"] == "crafting_table" for step in steps))
                    self.assertLess(row["state_after"]["crafting_table"], row["state"]["crafting_table"])
                    self.assertIsNotNone(row["evidence_after"]["table_pos"])
                if action == "seal_above" and row["evidence_after"]["three_deep"]:
                    self.assertTrue(any(step["native"]["place"] in ("dirt", "cobblestone") for step in steps))
        if receipt.parent.name == "mock":
            self.assertGreater(report["bc_macros"], 1)

    def test_real_budget_when_collected(self):
        budget_path = RUN / "eval/minerl/budget.json"
        if not budget_path.exists():
            self.skipTest("real evidence has not been collected")
        budget = read_json(budget_path)
        spent, allowed = budget["spent"], budget["max"]
        receipts = [read_json(path) for path in budget_path.parent.glob("*.launch.json")]
        for key in ("real_launches", "game_ticks", "macro_decisions", "elapsed_seconds"):
            self.assertAlmostEqual(spent[key], sum(row[key] for row in receipts))
        self.assertLessEqual(spent["real_launches"], allowed["max_starts"])
        self.assertLessEqual(spent["game_ticks"], allowed["max_ticks"])
        self.assertLessEqual(spent["macro_decisions"], allowed["max_macros"])
        self.assertLessEqual(spent["elapsed_seconds"], allowed["wall_seconds"])
        self.assertEqual(budget["training"], {"decisions": 0, "episodes": 0})
        self.assertEqual({row["seed"] for row in receipts}, set(allowed["seeds"]))
        self.assertTrue(all(row["game_ticks"] <= allowed["ticks_per_world"] for row in receipts))
