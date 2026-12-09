import unittest
import numpy as np
from mc_rl.visible_wood import WoodLesson, candidates


def scene(cells, y=0):
    grid = np.ones((9, 21, 21), dtype=int)
    logs = []
    for x, h, z, code in cells:
        grid[h + 3, z + 10, x + 10] = code
        if code == 2:
            logs.append((x, h + 0.5, z))
    return dict(x=0.5, y=0, z=0.5, yaw=y, pitch=0, log=0, ticks=0), dict(grid=grid, logs=logs, ray={})


class TestLesson(unittest.TestCase):
    def test_hidden_direction_unobservable(self):
        for cells in ([], [(1, 1, -4, 2)], [(-1, 1, -4, 2)], [(0, 1, 2, 3), (0, 1, 4, 2)]):
            st, p = scene(cells)
            self.assertFalse(candidates(st, p))
            self.assertEqual(WoodLesson().choose(st, p), "turn_right")

    def test_visible_without_reach(self):
        for x, name in ((-2, "turn_right"), (2, "turn_left"), (0, "forward")):
            st, p = scene([(x, 1, 6, 2)])
            self.assertEqual(WoodLesson().choose(st, p), name)

    def test_center_only_and_no_infinite_chop(self):
        st, p = scene([(0, 1, 3, 2)])
        policy = WoodLesson()
        self.assertNotEqual(policy.choose(st, p), "chop")
        p["ray"] = {"hit": "block", "type": "log", "distance": 2.5}
        for j in range(1, 4):
            st["ticks"] = j * 48
            self.assertEqual(policy.choose(st, p), "chop")
        st["ticks"] += 48
        self.assertEqual(policy.choose(st, p), "back")

    def test_pickup_needs_observed_break(self):
        st, p = scene([(0, 1, 3, 2)])
        p["ray"] = {"hit": "block", "type": "log", "distance": 2.5}
        pol = WoodLesson()
        self.assertEqual(pol.choose(st, p), "chop")
        st["ticks"] = 48
        p["grid"][4, 10 + 3, 10] = 1
        p["logs"] = []
        p["ray"] = {}
        self.assertEqual(pol.choose(st, p), "forward")
        self.assertEqual(pol.audit["reason"], "collect_after_break")
