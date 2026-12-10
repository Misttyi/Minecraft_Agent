"""Real-recording regressions: omitted boundaries must not complete a chain."""
import copy
import unittest

from evidence.agent2.phase0.common import ROOT, replay
from evidence.agent2.phase0.priority_audit import detect


class PriorityChains(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tools = replay(ROOT / 'evidence/agent2/replays/tools_3131.npz')[0]
        cls.water = replay(ROOT / 'evidence/agent2/dagger01/raw/survive_day_3972_water.npz')[0]

    def names(self, trace, lo, hi):
        return {c['chain'] for c in detect(trace, lo, hi)[0]}

    def test_real_return_has_both_inventory_products(self):
        self.assertIn('resupply_return_original_table_make_tools', self.names(self.tools, 0, 111))

    def test_split_at_return_cannot_join_across_gap(self):
        for lo, hi in [(0, 107), (108, 111)]:
            self.assertNotIn('resupply_return_original_table_make_tools', self.names(self.tools, lo, hi))

    def test_attempted_pickaxe_without_gain_is_not_success(self):
        trace = copy.deepcopy(self.tools)
        for r in trace:
            r['wooden_pickaxe'] = 0
        self.assertNotIn('resupply_return_original_table_make_tools', self.names(trace, 0, 111))

    def test_changed_table_identity_is_not_original_table(self):
        trace = copy.deepcopy(self.tools)
        trace[108]['table_pos'] = [0, 0, 0]
        self.assertNotIn('resupply_return_original_table_make_tools', self.names(trace, 0, 111))

    def test_real_air_dry_resource_and_left_censoring(self):
        chains, _ = detect(self.water, 0, 16)
        chain = next(c for c in chains if c['chain'] == 'air_restored_dry_then_resource')
        self.assertEqual(chain['evidence_observations']['restored'], 2)
        self.assertEqual(chain['evidence_observations']['dry_ground'], 12)
        self.assertFalse(chain['evidence_observations']['entry_observed'])

    def test_air_restoration_does_not_imply_dry_ground(self):
        trace = copy.deepcopy(self.water)
        for r in trace:
            r['foot'] = 7
        names = self.names(trace, 0, 16)
        self.assertIn('air_restored_then_resource', names)
        self.assertNotIn('air_restored_dry_then_resource', names)

    def test_missing_final_pickup_boundary_cannot_complete(self):
        self.assertNotIn('air_restored_dry_then_resource', self.names(self.water, 0, 15))


if __name__ == '__main__':
    unittest.main()
