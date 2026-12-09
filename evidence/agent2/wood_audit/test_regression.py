"""Check actual Expert dispatch on the same controlled dusk/dig states (no model update)."""

import unittest
import numpy as np
from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv, make_base_factory
from .candidate import Candidate, RecoveryCandidate


class Regression(unittest.TestCase):
    def test_dusk_without_digging_early(self):
        for name, tick, depth, soil in [
            ("day", 10792, 0, 4),
            ("dusk", 10800, 0, 4),
            ("unsafe", 10800, 0, 7),
            ("two", 11200, 2, 4),
            ("three", 11200, 3, 4),
        ]:
            result = []
            for cls in (Expert, Candidate, RecoveryCandidate):
                expert = cls(17)
                env = TaskEnv(make_base_factory("mock"), expert=expert)
                try:
                    env.reset("survive_day", 17)
                    grid = np.ones((9, 21, 21), dtype=np.int8)
                    grid[:3] = soil
                    env.priv = dict(env.priv, grid=grid.ravel(), ray=None)
                    st = env.state
                    st.update(
                        ticks=tick, wooden_sword=1, wooden_pickaxe=1, hand="wooden_pickaxe", pitch=85, dirt=4
                    )
                    env.mem.ticks = tick
                    if depth:
                        expert.shaft_anchor = st["x"], st["y"] + depth, st["z"]
                    result.append(expert.act(st, env.priv, env.mem, env.tracker))
                finally:
                    env.close()
            self.assertEqual(len(set(result)), 1, (name, result))
            if name in ("day", "unsafe", "three"):
                self.assertNotEqual(result[0], "dig_down", (name, result))
            if name == "two":
                self.assertIn(
                    result[0],
                    (
                        "dig_down",
                        "turn_left",
                        "turn_right",
                        "turn_left_big",
                        "turn_right_big",
                        "forward",
                        "look_down",
                    ),
                    (name, result),
                )
            if name == "dusk":
                self.assertEqual(result[0], "dig_down", (name, result))
            if name == "three":
                self.assertEqual(result[0], "seal_above", result)
