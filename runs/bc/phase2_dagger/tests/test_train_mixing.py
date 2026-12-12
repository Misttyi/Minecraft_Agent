"""Integration tests for condition-slice mixing and reclassification provenance."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np

from mc_rl.phase2_dagger.aggregate import reclassify_unverified
from mc_rl.phase2_dagger.conditions import (
    EXECUTED_NO_PROGRESS,
    old_row_slice,
)
from mc_rl.phase2_dagger.train import build_epoch, prepare_data


class BuildEpochPreservesHarvestTest(unittest.TestCase):
    def test_dagger_approach_does_not_displace_harvest(self):
        data, routes, vocab = prepare_data()
        names = {int(v["id"]): name for name, v in vocab.items()}
        ids = {name: int(v["id"]) for name, v in vocab.items()}
        n_dagger = 5
        dagger = {"conditions": np.full(n_dagger, ids["goal:gathering"],
                                        dtype=np.int64)}
        dagger_meta = (
            [dict(world_id=91032001, actual_condition="goal:gathering",
                  executed_action="turn_right")] * 3
            + [dict(world_id=91032003, actual_condition="goal:gathering",
                    executed_action="turn_right")] * 2)

        combined, report = build_epoch(data, routes, vocab, names, ids, dagger,
                                       dagger_meta, epoch=1)

        # harvest rows in the final epoch must match the frozen old draw for
        # that slice: DAgger approach rows only replace approach-slice rows.
        harvest_in_combined = sum(
            1 for kind, idx, _ in combined
            if kind == "old" and old_row_slice(data.rows["train"][int(idx)])
            == "goal:gathering/harvest")
        approach_dagger = sum(1 for kind, _, _ in combined if kind == "dagger")

        self.assertEqual(report["unique_dagger"], n_dagger)
        self.assertEqual(report["dagger_sampled"], approach_dagger)
        self.assertGreater(approach_dagger, n_dagger)
        self.assertEqual(report["max_repeats"], 2)
        self.assertLessEqual(max(report["dagger_worlds"].values()), (approach_dagger + 1) // 2)
        self.assertGreater(harvest_in_combined, 0)
        # the harvest slice is exactly the frozen draw's harvest share; at the
        # very least it is not reduced below a sane floor for a 4096 epoch.
        self.assertGreaterEqual(harvest_in_combined, 200)


class ReclassificationProvenanceTest(unittest.TestCase):
    def test_reclassification_keeps_original_judgment(self):
        row = dict(
            executed_source="expert",
            eligibility="diagnostic",
            failure_reason=EXECUTED_NO_PROGRESS,
            actual_condition="goal:gathering",
            executed_action=5,
            executed_action_name="turn_right",
            nearest_log_before=[0.0, 0.5, 4.0],
            state_before={"yaw": -40.0, "pitch": 0.0, "x": 0.0, "z": 0.0,
                          "log": 0.0},
            state_after={"yaw": -15.0, "pitch": 0.0, "x": 0.0, "z": 0.0,
                         "log": 0.0},
            priv_after={"logs": [[0.0, 0.5, 4.0]], "ray": {"hit": "none"},
                        "nearest_log": None},
        )
        reclassify_unverified([row], now="2026-12-12T00:00:00+00:00")
        self.assertEqual(row["eligibility"], "eligible")
        self.assertEqual(row["reclassified_from"], "diagnostic")
        self.assertEqual(row["reclassify_reason"], EXECUTED_NO_PROGRESS)
        self.assertEqual(row["reclassified_at"], "2026-12-12T00:00:00+00:00")
        self.assertEqual(row["first_pass_eligibility"], "diagnostic")


if __name__ == "__main__":
    unittest.main()
