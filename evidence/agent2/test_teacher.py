"""Check the teacher's control decisions at required skill boundaries, without Minecraft."""

import unittest
from unittest.mock import patch
import numpy as np

from mc_rl.expert import Expert, block_at, sight_cells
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

    def test_visible_log_without_yield_is_abandoned(self):
        self.env.reset("wood", 42)
        grid = np.ones((9, 21, 21), dtype=np.int8)
        grid[4, 12, 10] = 2
        self.env.priv = dict(grid=grid.ravel(), logs=[(0, 1.5, 2)], entities=[],
                             ray=dict(hit="block", type="log", distance=1.5))
        st = dict(x=-0.5, y=70, z=0.5, yaw=0, pitch=0)
        self.assertEqual(self.choose(400, **st), "chop")
        for tick in range(448, 881, 48):
            action = self.choose(tick, **st)
        self.assertEqual(action, "turn_right_big")
        self.assertIn((-1, 71, 2), self.teacher.blacklist)

    def test_failed_torch_placement_changes_direction(self):
        self.env.reset("torch", 42)
        self.assertEqual(self.choose(800, torch=4), "place_torch")
        self.env.mem.last_macro = "place_torch"
        self.assertEqual(self.choose(816, torch=4), "turn_right_big")
        self.assertEqual(self.choose(824, torch=4), "place_torch")

    def test_ore_contact_requires_removal_of_the_aimed_block(self):
        self.env.reset("torch", 42)
        grid = np.ones((9, 21, 21), dtype=np.int8)
        grid[:3] = 5
        grid[4, 12, 10] = 6
        self.env.priv = dict(grid=grid.ravel(), entities=[dict(name="item", dx=0, dy=1, dz=2)],
                             ray=dict(hit="block", type="coal_ore", distance=1.5))
        st = dict(x=-0.5, y=70, z=0.5, hand="wooden_pickaxe", wooden_pickaxe=1, cobblestone=1,
                  yaw=0, pitch=0)
        self.assertEqual(self.choose(800, **st), "chop")
        self.assertEqual(self.teacher.ore_target[0], (-1, 71, 2))
        self.env.mem.last_macro = "chop"
        self.assertEqual(self.choose(848, **st), "chop")
        self.assertIsNone(self.teacher.ore_pickup)
        grid[4, 12, 10] = 1
        self.env.priv["ray"] = None
        state = dict(self.env.state, **st, ticks=896)
        result = self.teacher.coal_observation(state, self.env.priv, "chop")
        self.assertTrue(result["ore_removed"])
        self.assertEqual((result["nearby_items"], result["coal_delta"]), (1, 0))
        self.assertEqual(self.teacher.coal_observation(state, self.env.priv, "forward"), {})
        self.choose(896, **st)
        self.assertIsNotNone(self.teacher.ore_pickup)
        self.choose(904, coal=1, stick=1, **st)
        self.assertIsNone(self.teacher.ore_pickup)

    def test_unchanged_meal_retries_then_changes_aim(self):
        self.env.reset("eat", 42)
        st = dict(meat=1, beef=1, hand="beef", food=19)
        self.assertEqual(self.choose(400, **st), "eat")
        self.env.mem.last_macro = "eat"
        self.assertEqual(self.choose(440, **st), "eat")
        self.assertEqual(self.choose(480, **st), "look_up")
        self.env.mem.last_macro = "look_up"
        self.assertEqual(self.choose(488, **st), "eat")

    def test_final_shaft_block_is_cut_from_a_supported_side(self):
        # Hand-built two-deep shaft. Model the worst case: a long strike clears every
        # dirt block along its ray. Check the actual original floor after each strike.
        import math
        grid = np.full((9, 21, 21), 4, dtype=np.int8)
        grid[3:, 10, 10] = 1
        state = dict(self.env.state, x=.5, y=64., z=.5, yaw=0., pitch=85., ticks=10848, dirt=3)
        self.teacher.shaft_anchor = (.5, 66., .5)
        for _ in range(60):
            priv = dict(grid=grid.ravel(), entities=[], ray=None)
            beam = list(sight_cells(state, state["yaw"], state["pitch"]))
            solid = next(((cell, d) for cell, d in beam if block_at(grid, state, cell) == 4), None)
            if solid:
                priv["ray"] = dict(hit="block", type="dirt", distance=solid[1])
            move = self.teacher.shelter(state, self.env.tracker, priv)
            if move == "seal_above":
                break
            if move == "chop":
                for (x, y, z), _ in beam:
                    ix, iy, iz = x - math.floor(state["x"]) + 10, y - 64 + 3, z - math.floor(state["z"]) + 10
                    if 0 <= iy < 9:
                        grid[iy, iz, ix] = 1
            elif move == "forward":
                dx = round(-math.sin(math.radians(state["yaw"])))
                dz = round(math.cos(math.radians(state["yaw"])))
                state["x"] += dx
                state["z"] += dz
                grid = np.roll(grid, (-dz, -dx), axis=(1, 2))
                if (state["x"], state["z"]) == (.5, .5) and grid[2, 10, 10] == 1:
                    state["y"] = 63.
                    grid = np.roll(grid, 1, axis=0)
            elif move in ("look_down", "look_up"):
                state["pitch"] += 15 if move == "look_down" else -15
            elif move.startswith("turn_"):
                angle = 60 if move.endswith("_big") else 15
                state["yaw"] += angle if "right" in move else -angle
            else:
                self.fail(move)
            state["ticks"] += 48 if move == "chop" else 8
            self.assertEqual(block_at(grid, state, (0, 62, 0)), 4)
        self.assertEqual(move, "seal_above")
        self.assertEqual((state["x"], state["y"], state["z"]), (.5, 63., .5))

    def test_food_reserve_and_urgency(self):
        self.assertEqual(self.choose(14000, food=16, meat=2, hand="beef", beef=2), "eat")
        self.assertEqual(self.choose(10400, food=11, meat=1, hand="beef", beef=1), "eat")


if __name__ == "__main__":
    unittest.main()
