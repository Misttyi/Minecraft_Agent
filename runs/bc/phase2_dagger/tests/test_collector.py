"""Collector contract tests (no MineRL; run inside the verified container)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np

from mc_rl.phase2_dagger.constants import CHECKPOINT_SHA256, PRIMARY_CONDITION, WEIGHTS
from mc_rl.phase2_dagger.collector import DaggerCollector
from mc_rl.phase2_dagger.conditions import (
    CONDITION_MISMATCH,
    EXPERT_UNSUPPORTED,
    MASK_ILLEGAL,
    nearest_log,
    _target_angles,
)
from mc_rl.phase0_v2_data import file_sha


def _state(x=0.0, y=64.0, z=0.0, yaw=0.0, pitch=0.0):
    return {"x": x, "y": y, "z": z, "yaw": yaw, "pitch": pitch,
            "log": 0.0, "stuck": 0.0}


class FrozenInputTests(unittest.TestCase):
    def test_cbc11_sha_matches(self):
        self.assertEqual(file_sha(WEIGHTS), CHECKPOINT_SHA256)


class GeometryTests(unittest.TestCase):
    def test_nearest_log_reachable_filter(self):
        state = _state()
        priv = {"logs": [(0.5, 0.5, 3.0), (0.5, 6.0, 3.0)], "ray": {}}
        nearest = nearest_log(state, priv)
        self.assertEqual(nearest, (0.5, 0.5, 3.0))

    def test_target_angles_point_forward(self):
        state = _state(yaw=0.0)
        yaw, pitch, horiz = _target_angles(state, (0.0, 0.5, 4.0))
        self.assertAlmostEqual(yaw, 0.0, places=2)
        self.assertGreater(horiz, 3.9)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        from scripts.phase2_dagger import load_frozen_runtime_agent

        self.agent = load_frozen_runtime_agent()
        self.collector = DaggerCollector(self.agent)

    def _validate(self, expert, state, priv):
        ok, reason = self.collector._validate(
            PRIMARY_CONDITION, priv, state, expert, {}, 0,
            {"course_mask": np.ones(33, dtype=bool),
             "effective_mask": np.ones(33, dtype=bool)})
        return ok, reason

    def test_turn_toward_log_accepted(self):
        state = _state(yaw=0.0)
        priv = {"logs": [(0.0, 0.5, 4.0)], "ray": {"hit": "none"}}
        # log is at +z, yaw 0 looks at +z; force a right turn correction by yawing left
        state["yaw"] = -40.0
        ok, _ = self._validate("turn_right", state, priv)
        self.assertTrue(ok)

    def test_forward_without_alignment_rejected(self):
        state = _state(yaw=90.0)
        priv = {"logs": [(0.0, 0.5, 4.0)], "ray": {"hit": "none"}}
        ok, reason = self._validate("forward", state, priv)
        self.assertFalse(ok)
        self.assertEqual(reason, CONDITION_MISMATCH)

    def test_no_reachable_log_unsupported(self):
        state = _state()
        priv = {"logs": [], "ray": {"hit": "none"}}
        ok, reason = self._validate("turn_right", state, priv)
        self.assertFalse(ok)
        self.assertEqual(reason, EXPERT_UNSUPPORTED)

    def test_mask_rejection(self):
        state = _state(yaw=-40.0)
        priv = {"logs": [(0.0, 0.5, 4.0)], "ray": {"hit": "none"}}
        row = {"course_mask": np.ones(33, dtype=bool),
               "effective_mask": np.ones(33, dtype=bool)}
        row["effective_mask"][5] = False  # turn_right index
        ok, reason = self.collector._validate(PRIMARY_CONDITION, priv, state,
                                              "turn_right", {}, 0, row)
        self.assertFalse(ok)
        self.assertEqual(reason, MASK_ILLEGAL)


class IsolationTests(unittest.TestCase):
    def test_student_ignores_privileged(self):
        from mc_rl.mock_env import MockSurviveEnv
        from survive_day.eval import AgentEnvView
        from scripts.phase2_dagger import load_frozen_runtime_agent

        def run(seed, mutate):
            env = MockSurviveEnv(seed=seed, action_repeat=1, privileged=True)
            view = AgentEnvView(env)
            agent = load_frozen_runtime_agent()
            agent.decision_limit = 3000
            raw = env.reset()
            actions = []
            tick = 0
            for _ in range(60):
                if mutate:
                    raw = dict(raw)
                    raw["privileged"] = {"logs": [(999.0, 999.0, 999.0)],
                                         "entities": [], "ray": {"hit": "none"}}
                action = agent(raw, view, tick=tick)
                if action is None:
                    break
                raw, _, done, info = env.step(action)
                tick = int(info["survival_steps"])
                if done:
                    break
                if len(agent.macros) > len(actions):
                    actions.append(agent.macros[-1])
            env.close()
            return actions

        base = run(91032001, mutate=False)
        mutated = run(91032001, mutate=True)
        self.assertEqual(base, mutated)
        self.assertGreater(len(base), 0)

    def test_shadow_mode_matches_frozen_routing(self):
        from mc_rl.mock_env import MockSurviveEnv
        from survive_day.eval import AgentEnvView
        from scripts.phase2_dagger import load_frozen_runtime_agent

        def run(collector_mode):
            env = MockSurviveEnv(seed=91032001, action_repeat=1, privileged=True)
            view = AgentEnvView(env)
            agent = load_frozen_runtime_agent()
            agent.decision_limit = 3000
            if collector_mode:
                runner = DaggerCollector(agent, target_conditions=set())
            else:
                runner = agent
            raw = env.reset()
            tick = 0
            macros = []
            for _ in range(80):
                action = runner(raw, view, tick=tick)
                if action is None:
                    break
                if len(agent.macros) > len(macros):
                    macros.append(agent.macros[-1])
                raw, _, done, info = env.step(action)
                tick = int(info["survival_steps"])
                if done:
                    break
            env.close()
            return macros

        frozen = run(collector_mode=False)
        shadow = run(collector_mode=True)
        self.assertEqual(frozen, shadow)
        self.assertGreater(len(frozen), 0)


if __name__ == "__main__":
    unittest.main()
