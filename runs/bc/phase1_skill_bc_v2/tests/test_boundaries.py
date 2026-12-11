import copy
import unittest

import numpy as np

from mc_rl.macros import MACRO_INDEX
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.skill_agent import Dispatch, SkillAgent
from mc_rl.skill_bc import read_json, route_mask
from scripts.phase1_skill_bc import DEFAULT_RUN, load_agent
from survive_day.eval import AgentEnvView


class BoundaryTests(unittest.TestCase):
    def setup_pair(self, repeat=8):
        world = MockSurviveEnv(seed=501, action_repeat=repeat)
        observation = world.reset()
        view = AgentEnvView(world)
        calls = []

        def policy(obs, mode):
            calls.append((mode, obs["mask"].copy()))
            scores = np.arange(33, dtype=float)
            scores[MACRO_INDEX["attack"]] = 100
            scores[MACRO_INDEX["forward"]] = 99
            return scores

        agent = SkillAgent(policy, dispatch=Dispatch.load(DEFAULT_RUN / "dispatch.json"),
                           detector=None, routes=read_json(DEFAULT_RUN / "routes.json"))
        self.addCleanup(world.close)
        return agent, world, observation, view, calls

    def test_multiple_macro_boundaries_and_reset_both_repeats(self):
        for repeat in (1, 8):
            with self.subTest(repeat=repeat):
                a, env, obs, view, calls = self.setup_pair(repeat)
                for step in range(64):
                    action = a(obs, view, tick=repeat * step)
                    self.assertIsNotNone(action)
                    obs, *_ = env.step(action)
                self.assertGreater(len(calls), 2)
                self.assertEqual(a.boundaries[0]["actual_condition"], "goal:gathering")
                for row in a.boundaries:
                    self.assertTrue(row["course_mask"][MACRO_INDEX[row["action"]]])
                    self.assertTrue(row["effective_mask"][MACRO_INDEX[row["action"]]])
                self.assertEqual(a.boundaries[0]["emitted_steps"], 8 // repeat)
                a(env.reset(), AgentEnvView(env), tick=0)
                self.assertEqual(len(a.boundaries), 1)
                self.assertEqual(a.boundaries[0]["tick"], 0)
                self.assertFalse(a._trial_calls)

    def test_hidden_fields_irrelevant(self):
        a, _, obs, view, calls = self.setup_pair()
        b, _, _, view2, _ = self.setup_pair()
        changed = copy.deepcopy(obs)
        changed["privileged"] = dict(target_range=0, prey=True, danger=True, seed=-999)
        changed["world_seed"] = 444
        changed["teacher_decision"] = "sprint_jump"
        a(obs, view, tick=0)
        b(changed, view2, tick=0)
        self.assertEqual(a.boundaries[0], b.boundaries[0])
        mode, received = calls[0]
        course = np.asarray(a.boundaries[0]["course_mask"])
        np.testing.assert_array_equal(received, route_mask(mode, course, a.routes))

    def test_hunt_window_and_independent_attack_switch(self):
        a, _, obs, view, calls = self.setup_pair()
        obs["life_stats"]["food"] = 10
        a(obs, view, tick=10496)
        self.assertEqual(a.boundaries[-1]["candidate_condition"], "goal:hunting")
        self.assertTrue(calls[-1][1][MACRO_INDEX["attack"]])
        self.assertEqual(a.pending, "attack")
        a(obs, view, tick=10504)
        a(obs, view, tick=10512)
        self.assertEqual(a.boundaries[-1]["requested"].skill_id, "hunting")
        for i in range(3):
            a(obs, view, tick=10800 + i * 8)
        self.assertNotEqual(a.boundaries[-1]["requested"].skill_id, "hunting")
        self.assertFalse(route_mask("combat/engage", np.ones(33, dtype=bool),
                         {**a.routes, "combat": {"attack": False}})[MACRO_INDEX["attack"]])

    def test_hunt_timeout_no_inventory_progress(self):
        a, _, obs, view, _ = self.setup_pair()
        obs["life_stats"]["food"] = 10
        for i in range(100):
            a(obs, view, tick=i * 8)
        self.assertTrue(any(row["diagnostics"].get("hunt_timeout") for row in a.boundaries))
        self.assertNotEqual(a.boundaries[-1]["requested"].skill_id, "hunting")

    def test_low_air_and_damage_preempt_queued_macro(self):
        for key, value, skill in (("air", 50, "recovery"), ("life", 15, "combat")):
            a, _, obs, view, _ = self.setup_pair(repeat=1)
            a(obs, view, tick=0)
            self.assertTrue(a.queue)
            obs["life_stats"][key] = value
            a(obs, view, tick=1)
            self.assertEqual(a.boundaries[0]["interrupted"], "danger_preempted")
            self.assertEqual(a.boundaries[1]["requested"].skill_id, skill)

    def test_invalid_policy_and_old_dispatch(self):
        a, _, obs, view, _ = self.setup_pair()
        a.policy = lambda *_: np.full(33, np.nan)
        a(obs, view, tick=0)
        self.assertTrue(a.boundaries[-1]["bc_called"])
        self.assertEqual(a.boundaries[-1]["source"], "controller")
        self.assertTrue(a.boundaries[-1]["course_mask"][MACRO_INDEX[a.pending]])
        self.assertEqual(Dispatch.load().supported, frozenset())

    def test_empty_chops_switch_to_navigation_before_retrying_wood(self):
        a, _, obs, view, calls = self.setup_pair()
        original = a.policy

        def fixed(obs, mode):
            logits = original(obs, mode)
            if mode == "goal:gathering":
                logits[MACRO_INDEX["chop"]] = 200
            return logits

        a.policy = fixed
        for step in range(55):
            a(obs, view, tick=step * 8)
        stalled = [row for row in a.boundaries if row["requested"].reason == "gather_stalled"]
        self.assertTrue(stalled)
        self.assertEqual(stalled[0]["action"], "turn_right_big")
        self.assertIn("goal:navigation", [mode for mode, _ in calls])
        self.assertIn("goal:gathering", [mode for mode, _ in calls])

    def test_shelter_can_enter_dry_shaft_under_canopy(self):
        a, _, obs, view, _ = self.setup_pair()
        obs["location_stats"]["can_see_sky"] = 0
        obs["life_stats"]["air"] = 300
        a(obs, view, tick=10800)
        self.assertEqual(a.boundaries[-1]["executed"].phase_id, "site")
        a(obs, view, tick=10808)
        self.assertEqual(a.boundaries[-1]["requested"].phase_id, "dig")

    def test_tool_equip_previous_action_settles_in_python38(self):
        a, _, obs, view, _ = self.setup_pair()

        def policy(state, mode):
            scores = np.zeros(33)
            scores[MACRO_INDEX["equip_pickaxe"]] = 10
            return scores

        a.policy = policy
        obs["inventory"]["wooden_pickaxe"] = obs["inventory"]["wooden_sword"] = 1
        a(obs, view, tick=0)
        self.assertEqual(a.pending, "equip_pickaxe")
        obs["equipped_items"]["mainhand"]["type"] = "wooden_pickaxe"
        for step in range(1, 8):
            a(obs, view, tick=step * 8)
        self.assertTrue(a.boundaries[1]["previous_result"]["success"])

    def test_trained_checkpoint_on_real_dispatch(self):
        a = load_agent(DEFAULT_RUN)
        env = MockSurviveEnv(seed=502, action_repeat=8)
        self.addCleanup(env.close)
        obs, view = env.reset(), AgentEnvView(env)
        for step in range(40):
            action = a(obs, view, tick=step * 8)
            obs, *_ = env.step(action)
        self.assertGreater(sum(row.get("actual_condition") is not None and row["source"] == "bc"
                               for row in a.boundaries), 2)
