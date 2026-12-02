"""Run with python -m unittest scripts.test_agent2_foraging."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mc_rl.expert import Expert
from scripts.agent2_endurance import EnduranceExpert


class ForagingTest(unittest.TestCase):
    def setUp(self):
        grid = np.ones((9, 21, 21), dtype=np.uint8)
        grid[:3] = 4
        self.priv = {"grid": grid.ravel(), "entities": [], "logs": [], "ray": None}
        self.state = dict(
            x=0.5,
            y=64,
            z=0.5,
            ticks=400,
            hand="wooden_sword",
            wooden_sword=1,
            food=20,
            meat=0,
            stuck=0,
            air=300,
            yaw=0,
            pitch=0,
            log=0,
            cobblestone=0,
            coal=0,
        )
        self.teacher = Expert()
        self.teacher.reset(SimpleNamespace(name="hunt"))

    def test_return_to_prey_seen_before_sword(self):
        cow = dict(name="Cow", dx=16, dy=1, dz=9)
        with patch.object(self.teacher, "get_sword", return_value="chop"):
            self.teacher.act(self.state, dict(self.priv, entities=[cow]), None, None)
        with patch.object(self.teacher, "travel_to", return_value="forward") as route:
            self.assertEqual(self.teacher.hunt(dict(self.state, ticks=950), self.priv), "forward")
            self.assertEqual(route.call_args.args[-1], "sighting")

    def test_drop_takes_priority_over_attacking_another_animal(self):
        near = dict(name="Cow", dx=0, dy=0, dz=1)
        drop = dict(name="beef", dx=0, dy=0, dz=4)
        ray = dict(hit="entity", type="Cow", distance=1)
        with patch.object(self.teacher, "travel_to", return_value="forward") as route:
            action = self.teacher.hunt(self.state, dict(self.priv, entities=[near, drop], ray=ray))
            self.assertEqual(action, "forward")
            self.assertEqual(route.call_args.args[-1], "drop")

    def test_approach_cut_tree_until_log_pickup(self):
        self.teacher.reset(SimpleNamespace(name="wood"))
        priv = dict(self.priv, logs=[(0, 1.5, 3)], ray=dict(hit="block", type="log", distance=2.7))
        self.assertEqual(self.teacher.chop_toward(self.state, priv), "chop")
        self.assertIsNotNone(self.teacher.cut_block)
        self.assertEqual(self.teacher.chop_toward(dict(self.state, ticks=448), self.priv), "forward")

    def test_eat_immediately_when_eligible(self):
        eater = EnduranceExpert()
        eater.reset(SimpleNamespace(name="eat"))
        state = dict(self.state, hand="beef", meat=1, beef=1, food=19)
        self.assertEqual(eater.act(state, self.priv, None, None), "eat")

    def field(self, task="hunt"):
        from scripts.agent2_field import FieldExpert

        teacher = FieldExpert()
        teacher.reset(SimpleNamespace(name=task))
        return teacher

    def test_level_view_after_leaving_the_crafting_table(self):
        teacher = self.field()
        animal = dict(name="Pig", dx=0, dy=0, dz=6)
        action = teacher.hunt(dict(self.state, pitch=38.7), dict(self.priv, entities=[animal]))
        self.assertEqual(action, "look_level")

    def test_clear_nearby_foliage_before_replanning_the_chase(self):
        teacher = self.field()
        animal = dict(name="Pig", dx=0, dy=0, dz=6)
        ray = dict(hit="block", type="leaves", distance=0.4)
        self.assertEqual(teacher.hunt(self.state, dict(self.priv, entities=[animal], ray=ray)), "chop")

    def test_hit_only_while_looking_at_animal_if_in_reach(self):
        teacher = self.field()
        animal = dict(name="Cow", dx=0.5, dy=0, dz=2)
        ray = dict(hit="entity", type="Cow", distance=1.9)
        self.assertEqual(
            teacher.hunt(self.state, dict(self.priv, entities=[animal], ray=ray)), "attack"
        )

    def test_nearby_mob_triggers_retreat_after_health_loss(self):
        teacher = self.field("eat")
        teacher.health = 20
        hostile = dict(name="Zombie", dx=2, dy=0, dz=0)
        with patch.object(teacher, "travel_to", return_value="sprint_jump") as route:
            action = teacher.act(
                dict(self.state, life=16), dict(self.priv, entities=[hostile]), None, None
            )
        self.assertEqual(action, "sprint_jump")
        self.assertEqual(route.call_args.args[-1], "escape")
        self.assertLess(route.call_args.args[2][0], self.state["x"])

    def test_new_search_counts_the_area_visible_from_the_path(self):
        from scripts.agent2_habitat import HabitatExpert

        teacher = HabitatExpert()
        teacher.reset(SimpleNamespace(name="hunt"))
        state = dict(self.state, pitch=0)
        action = teacher.terrain_search(state, self.priv, False)
        self.assertEqual(action, "turn_right_big")
        self.assertEqual(len(teacher.covered), 9)
        self.assertTrue(all(t == state["ticks"] for t in teacher.covered.values()))

    def test_overhead_ice_is_cleared_if_no_surface_opening_is_visible(self):
        from scripts.agent2_habitat import HabitatExpert

        teacher = HabitatExpert()
        teacher.reset(SimpleNamespace(name="hunt"))
        grid = np.full((9, 21, 21), 7, dtype=np.uint8)
        grid[5] = 0
        state = dict(self.state, air=200, pitch=-80)
        priv = dict(self.priv, grid=grid.ravel(), ray=dict(hit="block", type="other", distance=1.0))
        self.assertEqual(teacher.swim_ashore(state, priv), "chop")
        self.assertNotEqual(teacher.swim_ashore(dict(state, ticks=448), priv), "chop")

    def test_physical_collision_clears_obstacle_without_far_path_replanning(self):
        from scripts.agent2_habitat import HabitatExpert

        teacher = HabitatExpert()
        teacher.reset(SimpleNamespace(name="hunt"))
        teacher.move_origin = self.state["x"], self.state["z"]
        ray = dict(hit="block", type="leaves", distance=0.5)
        self.assertEqual(teacher.walk_bearing(self.state, dict(self.priv, ray=ray), 0, 7), "chop")

    def test_stack_type_distinguishes_raw_meat_and_unrelated_drops(self):
        from scripts.agent2_livestock import read_entities

        source = dict(
            xpos=10,
            ypos=63,
            zpos=5,
            priv_entities=[
                dict(name="Item", type="minecraft:beef", quantity=2, x=12, y=63, z=7),
                dict(name="Item", type="leather", quantity=1, x=11, y=63, z=8),
                dict(name="Pig", id="p1", life=6, x=11, y=64, z=4),
            ],
        )
        cooked, tracks = read_entities(source)
        self.assertEqual([e["name"] for e in cooked["priv_entities"]], ["beef", "Item", "Pig"])
        self.assertEqual(source["priv_entities"][0]["name"], "Item")
        self.assertEqual(tracks[("Pig", 1.0, 1.0, -1.0)], ("p1", 6.0))

    def test_coastal_search_heads_back_to_confirmed_land(self):
        from scripts.agent2_inland import InlandExpert

        teacher = InlandExpert()
        teacher.reset(SimpleNamespace(name="hunt"))
        teacher.landmarks = [(0.5, 30.5)]
        self.assertAlmostEqual(teacher.coast_bearing(self.state, self.priv), 0)
        self.assertGreater(teacher.shore_goal[1], self.state["z"])

    def test_long_ray_is_only_a_genuine_visible_hit(self):
        from scripts.agent2_livestock import visible_hit

        info = dict(
            LineOfSight=dict(
                type="Pig", hitType="entity", x=22.0, y=64.0, z=9.0, distance=24.0, inRange=False
            )
        )
        self.assertEqual(visible_hit(info)[0], "Pig")
        self.assertIsNone(visible_hit({}))
        self.assertIsNone(visible_hit(dict(LineOfSight=dict(info["LineOfSight"], distance=52))))

    def test_stalled_visible_trunk_switches_to_direct_approach(self):
        from scripts.agent2_inland import InlandExpert

        teacher = InlandExpert()
        teacher.reset(SimpleNamespace(name="hunt"))
        teacher.wood_check = (self.state["x"], self.state["z"], 0, 0)
        priv = dict(self.priv, logs=[(0, 1.5, 6)])
        with patch.object(teacher, "walk_bearing", return_value="forward_jump") as direct:
            action = teacher.chop_toward(self.state, priv)
        self.assertEqual(action, "forward_jump")
        self.assertEqual(direct.call_count, 1)


if __name__ == "__main__":
    unittest.main()
