"""Regression checks for demonstration splits and offline validation metrics."""

import unittest

import numpy as np
import torch

from scripts.train_agent3_rework import evaluate, load_split, recovery_indices
from mc_rl.macros import MACRO_INDEX


class ConstantPolicy(torch.nn.Module):
    def forward(self, obs):
        logits = torch.zeros((len(obs["vec"]), obs["mask"].shape[1]))
        logits[:, 0] = 1.0
        return logits, torch.zeros(len(logits))


class ReworkTest(unittest.TestCase):
    def test_metrics_count_each_action_and_rare_label(self):
        data = {
            "vec": np.zeros((4, 61), dtype=np.float32),
            "pov": np.zeros((4, 64, 64, 3), dtype=np.uint8),
            "mask": np.ones((4, 33), dtype=bool),
            "labels": np.array([0, 1, 2, 1], dtype=np.int64),
        }
        counts = np.array([990, 5, 5] + [0] * 30)
        result = evaluate(ConstantPolicy(), data, counts, "cpu")
        self.assertEqual(result["samples"], 4)
        self.assertEqual(result["accuracy"], 0.25)
        self.assertEqual(result["rare_samples"], 3)
        self.assertEqual(result["rare_accuracy"], 0.0)
        self.assertAlmostEqual(result["macro_class_accuracy"], 1 / 3)
        self.assertEqual(sum(v["count"] for v in result["per_task"].values()), 4)

    def test_handoff_splits_are_seed_disjoint_and_have_expected_rows(self):
        for name, expected in (("repair_v1", (5197, 3756)), ("foraging_v3", (5462, 2969)),
                               ("recovery_v4", (2949, 1163))):
            with self.subTest(name=name):
                train, train_info = load_split(name, "train")
                valid, valid_info = load_split(name, "validation")
                self.assertEqual((len(train["labels"]), len(valid["labels"])), expected)
                self.assertTrue(set(train_info["seeds"]).isdisjoint(valid_info["seeds"]))
                self.assertTrue(set(train_info["files"]).isdisjoint(valid_info["files"]))

    def test_v4_event_indices_match_the_concatenated_shards(self):
        for split, meal_count in (("train", 3), ("validation", 1)):
            data, info = load_split("recovery_v4", split)
            groups = recovery_indices(info)
            self.assertEqual(len(groups["meal"]), meal_count)
            np.testing.assert_array_equal(data["labels"][groups["meal"]], [MACRO_INDEX["eat"]] * meal_count)
            self.assertTrue(np.all(data["labels"][groups["equipped"]] == MACRO_INDEX["equip_meat"]))


if __name__ == "__main__":
    unittest.main()
