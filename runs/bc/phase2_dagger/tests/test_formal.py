"""Regression checks against the published DAgger1.1 run, no training or game launch."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import torch

from mc_rl.phase2_dagger.constants import RUN, WEIGHTS, TRAIN_BUDGET
from mc_rl.phase2_dagger.train import choose_candidate, read_json, file_sha

ROUND = RUN / "round_01"
OUT = ROUND / "conditional"


class FormalRun(unittest.TestCase):
    def test_actual_consumption(self):
        rows = read_json(ROUND / "data/manifest.json")["rows"]
        seen = set()
        history = read_json(OUT / "history.json")
        self.assertLessEqual(len(history), TRAIN_BUDGET["max_epochs"])
        self.assertLessEqual(history[-1]["updates"], TRAIN_BUDGET["max_updates"])
        for epoch in history:
            sampling = epoch["sampling"]
            ids = sampling["consumed_ids"]
            seen.update(ids)
            self.assertEqual(sum(ids.values()), sampling["consumed"]["dagger"])
            self.assertLessEqual(max(ids.values()), TRAIN_BUDGET["dagger_per_row_cap"])
            self.assertGreater(sampling["weighted_share"], sampling["consumed_dagger_share"])
        self.assertEqual(seen, {row["row_id"] for row in rows})

    def test_candidate_is_distinct_and_evaluation_only(self):
        metrics = read_json(OUT / "offline_metrics.json")
        history = read_json(OUT / "history.json")
        self.assertIsNone(choose_candidate(history, metrics["baseline_primary"]))
        self.assertEqual(metrics["selection"], "evaluation_only")
        self.assertEqual(metrics["candidate_sha256"], file_sha(OUT / "bc.pt"))
        base, candidate = (torch.load(p, map_location="cpu", weights_only=True)
                           for p in (WEIGHTS, OUT / "bc.pt"))
        self.assertEqual(candidate["conditions"], base["conditions"])
        self.assertEqual(candidate["updates"], metrics["selected_updates"])
        self.assertTrue(any(not torch.equal(t, candidate["model"][k])
                            for k, t in base["model"].items()))


if __name__ == "__main__":
    unittest.main()
