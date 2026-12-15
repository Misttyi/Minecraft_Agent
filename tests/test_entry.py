"""Course import, low-level actions, frozen weights and cross-world reset checks."""
import unittest
from pathlib import Path
import hashlib
import json
import numpy as np


class EntryTests(unittest.TestCase):
    def test_entry_and_reset(self):
        from submission import agent
        from survive_day.eval import evaluate, write_report
        from mc_rl.mock_env import MockSurviveEnv
        self.assertTrue(callable(agent))
        self.assertTrue(callable(evaluate) and callable(write_report))
        for repeat in (1, 8, 1):
            env = MockSurviveEnv(seed=51701, action_repeat=repeat, privileged=False)
            try:
                obs = env.reset()
                self.assertNotIn("privileged", obs)
                for i in range(20):
                    action = agent(obs, env)
                    self.assertIsInstance(action, dict)
                    if i == 0:
                        self.assertEqual(agent.mem.decisions, 1)
                    self.assertEqual(set(action), set(env.action_space.no_op()))
                    obs, _, done, _ = env.step(action)
                    if done:
                        break
            finally:
                env.close()

    def test_arms(self):
        from submission import build_skill
        from mc_rl.task_env import TaskEnv, make_base_factory
        for name in 'wood craft tools hunt eat torch explore nightfall shelter'.split():
            policy = build_skill(name)
            env = TaskEnv(make_base_factory('mock', privileged=False, action_repeat=8))
            try:
                obs = env.reset(name, 51702)
                action = policy.decide(env.state, obs)
                self.assertTrue(action)
                self.assertEqual(policy.calls, 1)
                if hasattr(policy, 'expand'):
                    self.assertTrue(policy.expand(action, env.state))
            finally:
                env.close()

    def test_frozen(self):
        root = Path(__file__).resolve().parents[1]
        meta = json.loads((root / 'results/freeze.json').read_bytes())
        for name, key in (('best.pt', 'sha'), ('skill.pt', 'skill')):
            self.assertEqual(hashlib.sha256((root / 'weights' / name).read_bytes()).hexdigest(), meta[key])
        for path, digest in meta["hash"].items():
            if path.startswith('survive_day/') or path == 'mc_rl/tasks.py':
                self.assertEqual(hashlib.sha256((root / path).read_bytes()).hexdigest(), digest)

