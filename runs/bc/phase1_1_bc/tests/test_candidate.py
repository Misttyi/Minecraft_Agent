import unittest

import numpy as np

from mc_rl.macros import MACRO_INDEX
from mc_rl.mock_env import MockSurviveEnv
from scripts.phase1_1_bc import (MANAGER, RUN, CONFIG, QUOTAS, load_candidate,
                                  manager_contract, read_json)
from survive_day.eval import AgentEnvView


class FrozenCandidateTests(unittest.TestCase):
    def fixture(self, repeat):
        agent = load_candidate(RUN, MANAGER)
        world = MockSurviveEnv(seed=99441, action_repeat=repeat, privileged=False)
        self.addCleanup(world.close)
        return agent, world, world.reset(), AgentEnvView(world)

    def test_allocation_and_weight_budget(self):
        report = read_json(RUN / "preflight.log")
        first = report["first_sampling"]
        seq = np.load(RUN / "sampling/epoch_01.npy", allow_pickle=False)
        self.assertEqual(len(seq), sum(QUOTAS.values()))
        self.assertLessEqual(np.unique(seq[:, 0], return_counts=True)[1].max(), 4)
        self.assertEqual([first["slices"]["goal:gathering:" + phase] for phase in
                          ("approach", "pickup", "harvest")], [400, 350, 250])
        self.assertEqual(first["slices"]["goal:navigation:moving"], 500)
        self.assertEqual(first["slices"]["goal:navigation:big_turn"], 300)
        self.assertLessEqual(first["conditions"]["shelter/verify"], 150)
        self.assertTrue(report["copied_forward_equal"])
        selected = read_json(RUN / "conditional/offline_metrics.json")
        self.assertLessEqual(selected["updates"], CONFIG["max_updates"])

    def test_frozen_dispatch_conditions_and_active_shelter(self):
        interface, _ = manager_contract(MANAGER)
        cond = read_json(RUN / "condition_map.json")["conditions"]
        self.assertEqual({k: v["id"] for k, v in cond.items()},
                         {k: v["id"] for k, v in interface["conditions"].items()})
        self.assertEqual(cond["goal:shelter"]["source_phases"], ["shelter/site"])
        self.assertNotIn("shelter/verify", cond["goal:shelter"]["source_phases"])

    def test_bc_policy_legality_and_reset_at_both_repeats(self):
        for repeat in (1, 8):
            with self.subTest(repeat=repeat):
                a, env, obs, view = self.fixture(repeat)
                for i in range(200):
                    action = a(obs, view, tick=i * repeat)
                    self.assertIsNotNone(action)
                    obs, _, _, _ = env.step(action)
                rows = a.boundaries
                self.assertGreater(sum(r.get("bc_called", False) for r in rows), 2)
                self.assertIn("goal:gathering", {r.get("actual_condition") for r in rows})
                self.assertEqual(len(rows), len(a.observations))
                for row in rows:
                    j = MACRO_INDEX[row["action"]]
                    self.assertTrue(row["course_mask"][j])
                    self.assertTrue(row["effective_mask"][j])
                self.assertTrue(all(np.asarray(o["actual_model_input"]["vec"]).shape == (67,)
                                    for o in a.observations if o["actual_model_input"]))
                a(env.reset(), AgentEnvView(env), tick=0)
                self.assertEqual(len(a.boundaries), 1)
                self.assertEqual(len(a.observations), 1)

    def test_low_air_interrupts_queued_macro(self):
        a, _, obs, view = self.fixture(1)
        a(obs, view, tick=0)
        self.assertTrue(a.queue)
        obs["life_stats"]["air"] = 50
        a(obs, view, tick=1)
        self.assertEqual(a.boundaries[0]["interrupted"], "danger_preempted")
        self.assertEqual(a.boundaries[-1]["requested"].skill_id, "recovery")

    def test_dusk_maps_to_active_site_without_verify(self):
        a, _, obs, view = self.fixture(8)
        a(obs, view, tick=10800)
        self.assertEqual(a.boundaries[-1]["actual_condition"], "goal:shelter")
        self.assertNotEqual(a.boundaries[-1]["requested"].phase_id, "verify")

    def test_macro_cap_blocks_new_macro_even_with_queued_actions(self):
        a, _, obs, view = self.fixture(1)
        a.decision_limit = 1
        self.assertIsNotNone(a(obs, view, tick=0))
        self.assertTrue(a.queue)
        self.assertIsNone(a(obs, view, tick=1))
        self.assertEqual(len(a.macros), 1)
