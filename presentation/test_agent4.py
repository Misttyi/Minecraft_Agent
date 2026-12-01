"""4号独立回归测试。项目根目录运行 python -m unittest presentation.test_agent4 -v。"""
import json
import tempfile
import unittest

import numpy as np
import torch

from mc_rl.models import ActorCritic, load_checkpoint
from mc_rl.ppo import compute_gae, ppo_loss, train_ppo
from mc_rl.features import vector_size
from mc_rl.macros import NUM_MACROS
from mc_rl.vec_env import SubprocVecEnv


class MathRegression(unittest.TestCase):
    def test_gae_terminal_and_empty(self):
        a, r = compute_gae([1, 0, 2], [.5, .5, .5], [0, 1, 0], 1, .9, .8)
        np.testing.assert_allclose(a, [.59, -.5, 2.4], atol=1e-6)
        self.assertEqual(r.dtype, np.float32)
        self.assertEqual(len(compute_gae([], [], [], 0, .99, .95)[0]), 0)

    def test_mask_and_unlabelled_gradients(self):
        x = torch.tensor([[0., 0., 100.], [0., 0., 100.]], requires_grad=True)
        v = torch.zeros(2, requires_grad=True)
        mask = torch.tensor([[True, True, False]] * 2)
        loss, s = ppo_loss(x, v, mask, torch.tensor([0, 1]), torch.full((2,), -np.log(2)),
                           torch.tensor([1., -1.]), torch.ones(2), torch.tensor([1, -1]), .2, .5, .01, .5)
        loss.backward()
        self.assertAlmostEqual(s['entropy'], np.log(2), places=6)
        self.assertAlmostEqual(s['bc_loss'], np.log(2), places=6)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue((x.grad[:, 2] == 0).all())
        self.assertTrue(torch.isfinite(v.grad).all())

    def test_clipped_objective_and_no_bc(self):
        x = torch.zeros(1, 2, requires_grad=True)
        loss, s = ppo_loss(x, torch.zeros(1), torch.ones(1, 2, dtype=torch.bool), torch.tensor([0]),
                           torch.tensor([-np.log(4)], dtype=torch.float32), torch.tensor([1.]),
                           torch.zeros(1), torch.tensor([-1]), .2, .5, 0., 0.)
        self.assertAlmostEqual(s['pg_loss'], -1.2, places=6)
        self.assertEqual(s['clip_frac'], 1.)
        self.assertEqual(s['bc_loss'], 0.)
        self.assertTrue(torch.isfinite(loss))


class BudgetRegression(unittest.TestCase):
    def test_cnn_checkpoint_warmup_preserves_policy(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        model = ActorCritic(vector_size(), NUM_MACROS, arch='cnn')
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        vec = SubprocVecEnv(1, dict(kind='mock', expert=False, action_repeat=8))
        try:
            with tempfile.TemporaryDirectory() as run:
                train_ppo(vec, dict(tasks='wood', rollout_steps=4, epochs=1, minibatch=4,
                                    total_ticks=4, replay_every=0), run, init=model,
                          device='cpu', log_fn=lambda _: None)
                restored, _ = load_checkpoint(run + '/last.pt', 'cpu')
                self.assertEqual(restored.arch, 'cnn')
                for k, v in restored.state_dict().items():
                    if not k.startswith('v.'):
                        self.assertTrue(torch.equal(v, before[k]), k)
                self.assertFalse(torch.equal(restored.v.bias, before['v.bias']))
        finally:
            vec.close()

    def run_case(self, decisions, episodes, repeat):
        torch.set_num_threads(1)
        vec = SubprocVecEnv(3, dict(kind='mock', expert=False, action_repeat=repeat))
        try:
            with tempfile.TemporaryDirectory() as run:
                train_ppo(vec, dict(tasks='wood', arch='mlp', rollout_steps=8, epochs=1,
                                    minibatch=16, total_ticks=decisions, max_episodes=episodes,
                                    action_repeat=repeat, replay_every=0), run, device='cpu', log_fn=lambda _: None)
                with open(run + '/budget_summary.json', encoding='utf-8') as f:
                    summary = json.load(f)
                load_checkpoint(run + '/last.pt', 'cpu')
                self.assertLessEqual(summary['decision_steps'], decisions)
                self.assertLessEqual(summary['episodes_finished'], episodes)
                return summary
        finally:
            vec.close()

    def test_partial_rollout_exact_decision_limit(self):
        s = self.run_case(7, 100, 8)
        self.assertEqual(s['decision_steps'], 7)
        self.assertGreater(s['game_ticks'], 7)
        self.assertEqual(s['stop_reason'], 'decision_budget')

    def test_episode_limit_with_pending_workers(self):
        s = self.run_case(1000, 2, 80)
        self.assertEqual(s['episodes_finished'], 2)
        self.assertEqual(s['stop_reason'], 'episode_budget')

    def test_single_decision_update(self):
        self.assertEqual(self.run_case(1, 100, 1)['decision_steps'], 1)


if __name__ == '__main__':
    unittest.main()
