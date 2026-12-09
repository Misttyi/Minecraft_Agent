import unittest
import numpy as np
from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv, make_base_factory


class Altitude(unittest.TestCase):
    def test_lower_surface_and_real_hazards(self):
        env = TaskEnv(make_base_factory("mock"), expert=Expert(17))
        try:
            env.reset("survive_day", 17)
            base = dict(env.state, y=60.0, dy=-12.0, ticks=264, sky_light=0.8,
                        air=300, wooden_sword=0, wooden_pickaxe=0)
            grid = np.ones((9, 21, 21), dtype=np.int8)
            grid[:3] = 4
            for label, changes, ground, foot, expected in [
                ("dry_lower_ground", {}, 4, 1, True),
                ("falling", {"y": 60.4}, 4, 1, False),
                ("void", {}, 1, 1, False),
                ("water", {}, 4, 7, False),
                ("lava", {}, 8, 1, False),
                ("drowning", {"air": 200}, 4, 1, False),
                ("dark", {"sky_light": 0.1}, 4, 1, False),
                ("dusk", {"ticks": 10800}, 4, 1, False),
                ("tools_finished", {"wooden_sword": 1, "wooden_pickaxe": 1}, 4, 1, False),
            ]:
                st = dict(base, **changes)
                g = grid.copy()
                g[2, 10, 10], g[3, 10, 10] = ground, foot
                self.assertEqual(env.expert._safe_lower_wood_ground(st, {"grid": g}), expected, label)
            self.assertFalse(env.expert._safe_lower_wood_ground(base, None))
            env.expert.lower_wood_ground = True
            self.assertFalse(env.expert.in_danger(base))
            self.assertTrue(env.expert.in_danger(dict(base, air=200)))
            env.expert.reset(env.task)
            self.assertFalse(env.expert.lower_wood_ground)
            self.assertTrue(env.expert.in_danger(base))
        finally:
            env.close()

    def test_dispatch_leaves_home_loop_but_preserves_shelter(self):
        env = TaskEnv(make_base_factory("mock"), expert=Expert(17))
        try:
            env.reset("survive_day", 17)
            g = np.ones((9, 21, 21), dtype=np.int8)
            g[:3] = 4
            env.state.update(y=60., dy=-12., ticks=264, sky_light=0.8, air=300,
                             wooden_sword=0, wooden_pickaxe=0)
            env.priv = dict(env.priv, grid=g.ravel())
            env.expert.chop_toward = lambda *args: "attack"
            env.expert.go_home = lambda *args: "back"
            env.expert.shelter = lambda *args: "seal_above"
            self.assertEqual(env.expert.act(env.state, env.priv, env.mem, env.tracker), "attack")
            env.state["ticks"] = env.mem.ticks = 10800
            self.assertEqual(env.expert.act(env.state, env.priv, env.mem, env.tracker), "seal_above")
        finally:
            env.close()
