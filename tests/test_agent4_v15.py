"""Task isolation, frozen actor and reference action equivalence. No Minecraft."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from presentation import compare_v15 as run
from mc_rl import agent4_v8, agent4_v11, agent4_v12, agent4_v14
from mc_rl.mock_env import MockSurviveEnv
from survive_day.eval import AgentEnvView, agent_pov_size

EXPECTED = dict(explore='original', wood='original', craft='original', tools='original',
                hunt='v14', eat='v12', shelter='v1', nightfall='v11',
                survive_day='v1', torch='v6')


def observe(raw, size):
    if size == 192:
        raw['pov'] = raw['pov'].repeat(3, axis=0).repeat(3, axis=1)
    return raw


class Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_manifest(self):
        cfg = run.protocol()
        self.assertEqual(cfg['routes'], EXPECTED)
        self.assertEqual(cfg['schedule'], [list(x) for x in run.reference.PLAN])
        self.assertEqual(cfg['updates'], 297)
        self.assertFalse(cfg['training'])
        self.assertEqual(cfg['seeds'], [11,23,47,83,149,211,307,401,503,607])
        self.assertEqual(run.load_agent().task, 'survive_day')
        with self.assertRaises(ValueError):
            run.load_agent('unknown')
        for version in (8,11,12,14):
            path = run.OUT.parent / f'controller_v{version}_297' / 'protocol.json'
            prior = json.loads(path.read_bytes())
            self.assertEqual(prior['weight'], cfg['weight'])
            for key, value in prior['sources'].items():
                self.assertEqual(run.file_sha(run.ROOT / key), value, key)

    @torch.no_grad()
    def test_isolated_actions(self):
        models = {k:run.load_agent(k) for k in EXPECTED}
        self.assertEqual(len({id(m.mem) for m in models.values()}), 10)
        self.assertEqual(len({id(m.actor) for m in models.values()}), 10)
        weights = torch.load(run.WEIGHT, map_location='cpu', weights_only=True)['model']
        for name, agent in models.items():
            with self.subTest(task=name):
                source = {'hunt': agent4_v14, 'eat': agent4_v12,
                          'nightfall': agent4_v11}.get(name, agent4_v8)
                ref = source.load_agent(name)
                size = 192 if name in ('hunt','eat','torch') else 64
                self.assertEqual(agent_pov_size(agent), (size,size))
                self.assertIs(type(agent), type(ref))
                self.assertTrue(all(torch.equal(w,weights[k]) for k,w in agent.actor.state_dict().items()))
                env = MockSurviveEnv(seed=23, action_repeat=1, privileged=False)
                raw = env.reset()
                if size == 192:
                    env.inv.update(wooden_pickaxe=1, wooden_sword=1, stick=2, dirt=4)
                    env.hand = 'wooden_pickaxe' if name=='torch' else 'wooden_sword'
                    raw = env._obs()
                view = AgentEnvView(env)
                torch.manual_seed(44314)
                for tick in range(192):
                    observe(raw, size)
                    rng = torch.get_rng_state()
                    actual = agent(raw,view)
                    torch.set_rng_state(rng)
                    wanted = ref(raw,view)
                    self.assertEqual(actual.keys(), wanted.keys())
                    for k in wanted:
                        np.testing.assert_array_equal(actual[k], wanted[k])
                    rec = agent.last_transition
                    if rec is not None:
                        self.assertTrue(rec.course[rec.action] and rec.effective[rec.action])
                    raw,_,done,_ = env.step(actual)
                    self.assertFalse(done)
                self.assertEqual(agent.macros, ref.macros)
                agent(observe(env.reset(),size),AgentEnvView(env))
                self.assertEqual(agent.mem.ticks,0)
                env.close()

    def test_runner_both_sizes(self):
        class MockClient:
            def reset(self,seed):
                self.env = MockSurviveEnv(seed=seed,action_repeat=1,privileged=False)
                self.tick = 0
                return observe(self.env.reset(),self.size),self.env

            def step(self,act):
                raw,_,done,_ = self.env.step(act)
                self.tick += 1
                return observe(raw,self.size),done or self.tick==64,self.tick,True

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            results = {}
            for name in EXPECTED:
                game = MockClient()
                game.size = run.resolution(name)
                folder = out/name
                folder.mkdir()
                row = run.episode(game,folder,name,11,44014)
                self.assertEqual(row['arm'],'v15')
                self.assertEqual(row['version'],EXPECTED[name])
                self.assertEqual(row['trace_sha256'],run.file_sha(folder/'trace.jsonl.gz'))
                self.assertEqual(row['frames_sha256'],run.file_sha(folder/'frames.npz'))
                results[name,11] = row
                game.env.close()
            run.summarize(results,out)
            self.assertEqual(json.loads((out/'status.json').read_bytes())['completed'],10)
