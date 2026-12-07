"""Check the teacher's control decisions at required skill boundaries, without Minecraft."""

import unittest
import numpy as np

from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv, make_base_factory


class TeacherBoundaries(unittest.TestCase):
    def setUp(self):
        self.teacher = Expert(42)
        self.env = TaskEnv(make_base_factory("mock"), expert=self.teacher)
        self.addCleanup(self.env.close)
        self.env.reset("survive_day", 42)

    def choose(self, tick, **changes):
        st = dict(self.env.state, ticks=tick, **changes)
        self.env.mem.ticks = tick
        return self.teacher.act(st, self.env.priv, self.env.mem, self.env.tracker)

    def test_keep_three_logs_until_ingredients_are_available(self):
        self.assertNotEqual(self.choose(100, log=3), "craft_planks")
        self.assertEqual(self.choose(100, log=4), "craft_planks")

    def test_return_for_missing_tool(self):
        self.env.tracker.events["table_placed"] = 1
        st = dict(planks=5, stick=3, table_offset=(12, 0, 0), table_near=0, yaw=-90)
        self.assertEqual(self.choose(600, **st), "forward")

    def test_dusk_overrides_hunt(self):
        st = dict(wooden_sword=1, wooden_pickaxe=1, hand="wooden_sword", pitch=85)
        self.assertNotEqual(self.choose(10792, **st), "dig_down")
        self.assertEqual(self.choose(10800, **st), "dig_down")

    def test_no_fourth_block_after_failed_seal(self):
        st = self.env.state
        self.teacher.shaft_anchor = (st["x"], st["y"] + 3, st["z"])
        moves = [self.choose(11500, dirt=3) for _ in range(12)]
        self.assertIn("seal_above", moves)
        self.assertIn("back", moves)
        self.assertNotIn("dig_down", moves)

    def test_stone_shelter_site_equips_pickaxe(self):
        grid = np.ones((9, 21, 21), dtype=np.int8)
        grid[:3] = 5
        self.env.priv = dict(self.env.priv, grid=grid.ravel())
        self.assertEqual(self.choose(10800, wooden_pickaxe=1, hand="wooden_sword", dirt=4), "equip_pickaxe")
        self.assertEqual(
            self.choose(10808, wooden_pickaxe=1, hand="wooden_pickaxe", dirt=4, pitch=85), "dig_down"
        )
        self.assertNotEqual(
            self.choose(11000, wooden_pickaxe=1, hand="wooden_pickaxe", dirt=4, pitch=85), "dig_down"
        )

    def test_food_reserve_and_urgency(self):
        self.assertEqual(self.choose(14000, food=16, meat=2, hand="beef", beef=2), "eat")
        self.assertEqual(self.choose(10400, food=11, meat=1, hand="beef", beef=1), "eat")


if __name__ == "__main__":
    unittest.main()
