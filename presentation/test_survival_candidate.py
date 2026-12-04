"""标准观测下的候选策略回归测试。"""

import unittest

import numpy as np
import torch

from mc_rl import agents
from mc_rl.features import snapshot, vector_size
from mc_rl.macros import MACRO_INDEX, NUM_MACROS
from mc_rl.mock_env import MockSurviveEnv


class SurvivalCandidateTest(unittest.TestCase):
    def setUp(self):
        self.env = MockSurviveEnv(seed=11, privileged=False)
        self.obs = self.env.reset()
        self.obs["pov"][:] = [70, 140, 50]

    def make_agent(self, *preferred):
        from mc_rl.models import ActorCritic

        model = ActorCritic(vector_size(), NUM_MACROS, arch="mlp")
        with torch.no_grad():
            model.pi.weight.zero_()
            model.pi.bias.zero_()
            for score, macro in enumerate(reversed(preferred), start=1):
                model.pi.bias[MACRO_INDEX[macro]] = score
        candidate = getattr(agents, "SurvivalPolicyAgent", agents.PolicyAgent)
        return candidate(model, deterministic=True)

    def choose(self, agent, **conditions):
        state = snapshot(self.obs)
        state.update(conditions)
        return agent.choose(self.obs, state)

    def test_only_starts_shelter_before_dusk(self):
        agent = self.make_agent("dig_down", "seal_above", "forward")
        self.assertEqual(self.choose(agent, ticks=2400, sun=0.2, dirt=2), "forward")
        self.assertEqual(self.choose(agent, ticks=10792, dirt=2), "forward")
        self.assertEqual(self.choose(agent, ticks=10800, dirt=2), "dig_down")
        self.assertEqual(self.choose(agent, ticks=10848, y=62, dirt=2), "dig_down")
        self.assertEqual(self.choose(agent, ticks=10880, y=61, dirt=3), "seal_above")
        self.assertEqual(self.choose(agent, ticks=12032, y=61, sealed=1, sky=0), "sneak")
        agent.reset()
        self.assertNotIn(self.choose(agent, ticks=13000, dirt=2), ("dig_down", "seal_above"))

    def test_queued_dig_stops_as_soon_as_shaft_reaches_three_blocks(self):
        agent = self.make_agent("forward")
        self.env.action_repeat = 1
        self.env.ticks = agent.mem.ticks = 10800
        agent._env = self.env
        obs = self.env._obs()
        for _ in range(160):
            obs, _, _, _ = self.env.step(agent(obs, self.env))
            if self.env.sealed:
                break
        self.assertTrue(self.env.sealed)
        self.assertEqual(self.env.depth, 3)

    def test_explores_and_collects_enough_wood_before_crafting(self):
        agent = self.make_agent("craft_planks", "chop", "forward")
        self.assertEqual(self.choose(agent, dist=31, log=6), "forward")
        self.assertEqual(self.choose(agent, dist=32, log=5), "chop")
        self.assertEqual(self.choose(agent, dist=20, log=6), "craft_planks")
        self.assertEqual(self.choose(agent, dist=20, log=5, planks=4), "craft_planks")
        self.assertEqual(self.choose(agent, dist=20, log=4, planks=8), "craft_planks")
        self.assertEqual(self.choose(agent, dist=20, log=3, planks=12), "craft_table")
        self.assertEqual(self.choose(agent, dist=20, log=3, planks=8, crafting_table=1), "place_table")
        agent.reset()
        self.assertEqual(self.choose(agent, dist=20, log=6), "forward")

    def test_wooden_tools_follow_table_and_sticks(self):
        agent = self.make_agent("craft_stick", "craft_planks", "forward")
        agent.mem.table_pos = (0.5, 64.5, 1.9)
        state = dict(dist=32, log=3, planks=8, table_near=1)
        self.assertEqual(self.choose(agent, **state), "craft_stick")
        state.update(stick=4, planks=6)
        self.assertEqual(self.choose(agent, **state), "craft_sword")
        state.update(stick=3, planks=4, wooden_sword=1)
        self.assertEqual(self.choose(agent, **state), "craft_pickaxe")
        state.update(stick=1, planks=1, wooden_pickaxe=1, hand="wooden_sword", meat=5)
        self.assertEqual(self.choose(agent, **state), "forward")

    def test_automatically_eats_once_food_drops_enough_for_one_portion(self):
        agent = self.make_agent("look_level", "forward")
        agent.mem.table_pos = (0.5, 64.5, 1.9)
        state = dict(dist=32, log=3, wooden_sword=1, wooden_pickaxe=1, food=19, beef=2, meat=2)
        self.assertEqual(self.choose(agent, **state), "look_level")
        state["food"] = 17
        self.assertEqual(self.choose(agent, **state), "equip_meat")
        self.assertEqual(self.choose(agent, **state, hand="beef"), "eat")

    def test_hunts_visible_prey_instead_of_consuming_last_meat(self):
        agent = self.make_agent("eat", "look_level", "forward")
        self.obs["pov"][32:38, 30:34] = [240, 160, 150]
        agent.mem.table_pos = (0.5, 64.5, 1.9)
        state = dict(dist=32, log=3, wooden_sword=1, wooden_pickaxe=1, food=14, beef=1, meat=1)
        self.assertEqual(self.choose(agent, **state, hand="beef"), "equip_sword")
        self.assertEqual(self.choose(agent, **state, hand="wooden_sword"), "attack")

    def test_late_day_hunts_for_fifth_portion_while_food_is_full(self):
        agent = self.make_agent("look_level", "forward")
        agent.mem.table_pos = (0.5, 64.5, 1.9)
        self.obs["pov"][32:38, 30:34] = [240, 160, 150]
        state = dict(ticks=6800, dist=32, log=3, wooden_sword=1, wooden_pickaxe=1,
                     hand="wooden_sword", beef=4, meat=4)
        self.assertEqual(self.choose(agent, **state), "attack")
        state.update(beef=5, meat=5)
        self.assertEqual(self.choose(agent, **state), "look_level")

    def test_single_meal_never_consumes_last_meat(self):
        agent = self.make_agent("eat", "use", "forward")
        self.env.food = 10
        self.env.inv["beef"] = 2
        self.env.hand = "beef"
        self.env.use_progress = 24
        obs = self.env._obs()
        for _ in range(80):
            obs, _, _, _ = self.env.step(agent(obs, self.env))
        self.assertEqual(self.env.inv["beef"], 1)
        self.assertEqual(self.env.food, 13)

    def test_eats_in_shelter_only_when_a_reserve_can_remain(self):
        agent = self.make_agent("eat", "forward")
        self.assertEqual(self.choose(agent, ticks=10800, dirt=2), "dig_down")
        state = dict(ticks=10900, y=61, sealed=1, sky=0, food=17, hand="beef")
        self.assertEqual(self.choose(agent, **state, beef=1, meat=1), "sneak")
        self.assertEqual(self.choose(agent, **state, beef=2, meat=2), "eat")

    def test_explores_after_getting_tools_if_model_stares_in_place(self):
        agent = self.make_agent("look_level", "forward")
        agent.mem.table_pos = (0.5, 64.5, 1.9)
        self.assertEqual(self.choose(agent, dist=32, log=3, wooden_sword=1, wooden_pickaxe=1,
                                     hand="wooden_sword", stuck=6, meat=5), "forward")

    def test_keeps_later_daytime_search_near_the_work_area(self):
        agent = self.make_agent("forward")
        agent.mem.table_pos = (0.5, 64.5, 1.9)
        state = dict(dist=32, log=3, wooden_sword=1, wooden_pickaxe=1, hand="wooden_sword", yaw=0, meat=5)
        self.assertEqual(self.choose(agent, **state), "forward")
        self.assertEqual(self.choose(agent, **state, z=25.5), "turn_left_big")
        self.assertEqual(self.choose(agent, **state, z=15.5), "turn_left_big")
        self.assertEqual(self.choose(agent, **state, z=8.5), "forward")

    def test_turns_away_from_visible_water_before_entering(self):
        agent = self.make_agent("sprint_jump", "forward")
        self.assertEqual(self.choose(agent), "sprint_jump")
        self.obs["pov"][46:, 21:, :] = np.array([32, 64, 150], dtype=np.uint8)
        self.assertEqual(self.choose(agent), "turn_left_big")

    def test_gathering_recovers_from_repeated_turns(self):
        agent = self.make_agent("turn_left_big", "forward")
        self.obs["pov"][:] = [70, 140, 50]
        self.assertEqual(self.choose(agent, stuck=0), "turn_left_big")
        self.assertEqual(self.choose(agent, stuck=6), "forward")

    def test_gathering_approaches_and_chops_visible_trunk(self):
        agent = self.make_agent("turn_left_big", "forward")
        self.obs["pov"][:] = [70, 140, 50]
        self.obs["pov"][12:38, 30:34] = [100, 75, 40]
        self.assertEqual(self.choose(agent), "chop")
        self.assertEqual(self.choose(agent), "chop")
        self.assertEqual(self.choose(agent), "forward")

    def test_heads_back_to_last_dry_position_when_air_drops(self):
        agent = self.make_agent("forward")
        self.assertEqual(self.choose(agent, x=0.5, z=0.5, yaw=0), "forward")
        self.assertEqual(self.choose(agent, x=0.5, z=1.5, yaw=0, air=285), "turn_left_big")
        self.assertEqual(self.choose(agent, x=0.5, z=1.5, yaw=-170, air=280), "forward_jump")


if __name__ == "__main__":
    unittest.main()
