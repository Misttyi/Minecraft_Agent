"""Aggregation and deduplication contract tests."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np

from mc_rl.phase2_dagger.aggregate import (
    build_aggregate, deduplicate, eligible_records,
)
from mc_rl.phase2_dagger.constants import PRIMARY_CONDITION


def _row(rid, seed, tick, action=1, log_after=1.0):
    return dict(
        row_id=rid, world_id=str(seed), seed=seed, tick_before=tick,
        pre_sha256=rid, executed_source="expert", actual_condition=PRIMARY_CONDITION,
        success=True, executed_action=action, eligibility="eligible",
        pov=np.zeros((64, 64, 3), dtype=np.uint8),
        vec=np.zeros(67, dtype=np.float32),
        course_mask=np.ones(33, dtype=bool),
        effective_mask=np.ones(33, dtype=bool),
        state_before={"log": 0.0, "x": 0.0, "y": 64.0, "z": 0.0},
        state_after={"log": log_after, "x": 0.0, "y": 64.0, "z": 0.0},
        requested_skill="gathering", requested_phase="harvest",
        source_file="x.interventions.jsonl.gz",
    )


class AggregateTests(unittest.TestCase):
    def test_eligible_filters_non_expert(self):
        rows = [_row("a", 1, 0)]
        rows[0]["executed_source"] = "bc"
        kept, reasons = eligible_records(rows)
        self.assertEqual(kept, [])
        self.assertIn("not_expert_executed", reasons)

    def test_dedup_keeps_one_per_gain_event(self):
        rows = [_row("a", 1, 10, action=12), _row("b", 1, 20, action=12),
                _row("c", 2, 10, action=12)]
        kept = deduplicate(eligible_records(rows)[0])
        self.assertEqual(len(kept), 2)  # one per world for the same chop gain

    def test_aggregate_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [_row("a", 1, 10), _row("b", 2, 20)]
            n = build_aggregate(rows, {PRIMARY_CONDITION: 7}, Path(tmp))
            self.assertEqual(n, 2)
            with np.load(Path(tmp) / "dagger.npz", allow_pickle=False) as npz:
                self.assertEqual(npz["pov"].shape, (2, 64, 64, 3))
                self.assertEqual(npz["vec"].shape, (2, 67))
                self.assertEqual(npz["labels"].tolist(), [1, 1])
                self.assertEqual(npz["conditions"].tolist(), [7, 7])
            import json
            manifest = json.loads((Path(tmp) / "manifest.json").read_text())
            self.assertEqual(manifest["count"], 2)
            self.assertEqual(len(manifest["rows"]), 2)


if __name__ == "__main__":
    unittest.main()
