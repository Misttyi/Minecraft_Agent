"""Offline V15 release check. Does not start Java, training or official evaluation."""
from pathlib import Path
import gzip
import hashlib
import json
import statistics
import numpy as np
import torch

import submission
from survive_day.eval import AgentEnvView, agent_pov_size
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.agent4_v15 import load_agent, ROUTES

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / 'evidence/agent4/v15'


def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    cfg = json.loads((EV/'protocol.json').read_bytes())
    assert cfg['updates'] == 297 and cfg['training'] is False
    assert cfg['weight'] == submission.SHA256 and cfg['routes'] == dict(ROUTES)
    for f,h in cfg['sources'].items():
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest() == h, f
    rows = json.loads((EV/'status.json').read_bytes())['results']
    expected = {tuple(x) for x in cfg['schedule']}
    assert len(rows) == len(expected) == 100
    for x in rows:
        name,seed = x['task'],x['seed']
        expected.remove((name,seed,x['rng']))
        assert x['version']==ROUTES[name] and x['arm']=='v15' and x['weights']==cfg['weight']
        f = EV/'traces'/f'{name}_{seed}_v15.jsonl.gz'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==x['trace_sha256']
        with gzip.open(f) as stream:
            trace = [json.loads(line) for line in stream]
        assert len(trace)==x['decisions'] and trace[-1]['end']==x['ticks']
        assert trace[-1]['score']==x['score']
    day = [x for x in rows if x['task']=='survive_day']
    print("100 verified; sum of means",sum(x['score'] for x in rows)/10,
          "day median",statistics.median(x['ticks'] for x in day),
          "alive at 23800",sum(x['alive'] and x['ticks']>=23800 for x in day))
    agent = submission.agent
    ref = load_agent('survive_day')
    assert agent_pov_size(agent)==(64,64) and type(agent) is type(ref)
    for key, w in ref.actor.state_dict().items():
        assert torch.equal(w,agent.actor.state_dict()[key])
    with torch.no_grad():
        for seed in (11,23):
            env = MockSurviveEnv(seed=seed, action_repeat=1, privileged=False)
            try:
                raw = env.reset()
                view = AgentEnvView(env)
                for t in range(256):
                    state = torch.get_rng_state()
                    a = agent(raw,view)
                    torch.set_rng_state(state)
                    b = ref(raw,view)
                    assert a.keys()==b.keys() and agent.mem.ticks==t
                    for key in b:
                        np.testing.assert_array_equal(a[key],b[key])
                    raw,_,done,_ = env.step(a)
                    if done: break
            finally:
                env.close()
    print('V15_SUBMISSION_OK')


if __name__ == '__main__':
    check()
