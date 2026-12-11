"""Budget ledger precharge/settle tests."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from mc_rl.phase2_dagger.ledger import Ledger


class LedgerTests(unittest.TestCase):
    def test_precharge_settle(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp) / "budget.sqlite")
            launch = ledger.precharge("collect", 91032001, "collector")
            ledger.settle(launch, ticks=100, macros=12, wall_seconds=1.0)
            totals = ledger.totals("collect")
            self.assertEqual(totals["launches"], 1)
            self.assertEqual(totals["ticks"], 100)
            self.assertEqual(totals["macros"], 12)
            ledger.close()

    def test_failed_launch_counts_as_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp) / "budget.sqlite")
            launch = ledger.precharge("collect", 91032002, "collector")
            ledger.settle(launch, ticks=0, macros=0, wall_seconds=0.0,
                          error="boom", status="failed")
            self.assertEqual(ledger.totals("collect")["launches"], 1)
            ledger.close()


if __name__ == "__main__":
    unittest.main()
