"""Check the teacher's control decisions at required skill boundaries, without Minecraft."""

import unittest
from unittest.mock import patch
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

    def test_hunt_takes_connected_ground_around_a_wall(self):
        self.env.reset("hunt", 42)
        grid = np.ones((9, 21, 21), dtype=np.int8)
        grid[:3] = 4
        grid[3:6, 11, 9:12] = 5
        self.env.priv = dict(self.env.priv, grid=grid.ravel(), entities=[], ray=None)
        action = self.choose(800, wooden_sword=1, hand="wooden_sword", x=0.5, z=0.5, yaw=0)
        self.assertIn(action, ("turn_right_big", "turn_left_big", "turn_left", "turn_right"))
        self.assertTrue(self.teacher.search_path)

    def test_returns_to_a_herd_seen_before_crafting(self):
        self.env.reset("hunt", 42)
        grid = np.ones((9, 21, 21), dtype=np.int8)
        self.env.priv = dict(self.env.priv, grid=grid.ravel(), entities=[], ray=None)
        self.teacher.sighting = (15, -9, 100)
        with patch.object(self.teacher, "explore_land", return_value="forward") as route:
            self.assertEqual(self.choose(1200, wooden_sword=1, hand="wooden_sword", x=0, z=0), "forward")
        self.assertEqual(route.call_args.args[-1], (15, -9))

    def test_torch_starts_mining_only_after_equipping_pickaxe(self):
        self.env.reset("torch", 42)
        self.env.tracker.collected["log"] = 3
        self.assertEqual(self.choose(700, wooden_pickaxe=1, hand="wooden_sword"), "equip_pickaxe")

    def test_miner_leaves_a_blocked_approach(self):
        self.env.reset("torch", 42)
        grid = np.ones((9, 21, 21), dtype=np.int8)
        grid[:3] = 5
        grid[3, 15, 15] = 6
        self.env.priv = dict(self.env.priv, grid=grid.ravel(), entities=[])
        self.teacher.mine_mark = 0.5, 78, 0.5, 2000
        state = dict(x=0.5, y=78, z=0.5, hand="wooden_pickaxe", wooden_pickaxe=1, cobblestone=2)
        self.assertEqual(self.choose(2256, **state), "dig_down")
        self.assertEqual(self.choose(2304, **state), "dig_down")

    def test_shelter_tries_a_solid_dry_floor_after_waiting(self):
        grid = np.ones((9, 21, 21), dtype=np.int8)
        grid[:3] = 9
        self.env.priv = dict(self.env.priv, grid=grid.ravel(), ray=None)
        self.teacher.bank_wait = (0, 0), 10800
        state = dict(x=0.5, z=0.5, wooden_pickaxe=1, hand="wooden_pickaxe", cobblestone=2, pitch=85)
        self.assertEqual(self.choose(11000, **state), "dig_down")

    def test_airborne_runner_extends_lane_after_passing_endpoint(self):
        grid = np.ones((9, 21, 21), dtype=np.int8)
        grid[:2] = 4  # player's feet are now one block above the known running floor
        self.teacher.running_strip = dict(origin=(0.5, 0.5), floor=64, direction=(0, 1),
                                          bounds=[-8, 8], sign=1, last=5, since=100)
        state = dict(x=0.5, y=65.1, z=9.5, yaw=0, pitch=0, ticks=116)
        self.assertEqual(self.teacher.follow_running_strip(state, grid), "sprint_jump")
        self.assertGreater(self.teacher.running_strip["bounds"][1], 10)
        self.assertEqual(self.teacher.running_strip["sign"], 1)

    def test_swimmer_faces_a_low_bank(self):
        self.env.reset("eat", 42)
        grid = np.ones((9, 21, 21), dtype=np.int8)
        grid[:4] = 7
        grid[:4, :, 13:] = 4
        self.env.priv = dict(self.env.priv, grid=grid.ravel())
        action = self.choose(600, x=0.5, z=0.5, air=270, yaw=0)
        self.assertIn(action, ("turn_left", "turn_left_big"))
        self.assertLess(self.teacher.swim_mark[3], 360)
        self.assertGreater(self.teacher.swim_mark[3], 180)

    def test_engage_pig_after_clearing_line_of_sight(self):
        self.env.reset("hunt", 42)
        self.env.priv = dict(entities=[dict(name="Pig", dx=0, dy=0, dz=2)],
                             ray=dict(hit="block", type="log", distance=1))
        state = dict(wooden_sword=1, hand="wooden_sword", yaw=0, pitch=26)
        self.assertEqual(self.choose(400, **state), "chop")
        self.env.priv["ray"] = dict(hit="entity", type="Pig", distance=2)
        self.assertEqual(self.choose(448, **state), "attack")

    def test_blocked_miner_keeps_new_direction(self):
        self.env.reset("torch", 42)
        grid = np.ones((9, 21, 21), dtype=np.int8)
        grid[:3] = 5
        grid[3, 16, 10] = 6
        self.env.priv = dict(self.env.priv, grid=grid.ravel(), entities=[], ray=None)
        self.teacher.mine_heading = 0
        self.teacher.last_mine_stall = 0.5, 70, 0.5
        self.teacher.mine_mark = 0.5, 70, 0.5, 600
        state = dict(x=0.5, y=70, z=0.5, yaw=0, pitch=0,
                     wooden_pickaxe=1, hand="wooden_pickaxe", cobblestone=1)
        self.assertEqual(self.choose(800, **state), "back")
        self.assertEqual(self.choose(808, **state), "turn_right_big")

    def test_meal_lesson_eats_at_first_opportunity(self):
        self.env.reset("eat", 42)
        state = dict(hand="beef", beef=1, meat=1)
        self.assertNotEqual(self.choose(3000, food=20, **state), "eat")
        self.assertEqual(self.choose(3008, food=19, **state), "eat")

    def test_food_reserve_and_urgency(self):
        self.assertEqual(self.choose(14000, food=16, meat=2, hand="beef", beef=2), "eat")
        self.assertEqual(self.choose(10400, food=11, meat=1, hand="beef", beef=1), "eat")


if __name__ == "__main__":
    unittest.main()
