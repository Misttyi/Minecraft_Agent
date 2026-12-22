"""Run from the unpacked, overlaid TA tree with python -B - < verify_clean.py."""
import json
from pathlib import Path
import numpy as np
import torch
from submission import agent
from survive_day.eval import agent_pov_size, AgentEnvView, evaluate, write_report
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.agent4_v15 import ROUTES, resolution, load_agent
from mc_rl.agents import DaytimeScript
from mc_rl.imitation import bc_step
from mc_rl.expert import Expert
from mc_rl.ppo import compute_gae, ppo_loss

assert callable(agent) and agent_pov_size(agent)==(64,64)
assert not Path('runs').exists()
for name in ROUTES:
    policy=load_agent(name)
    assert policy.pov_size == resolution(name)
    print(name, type(policy).__name__, policy.pov_size)
reference=load_agent('survive_day')
for seed in (11,23):
    env=MockSurviveEnv(seed=seed, action_repeat=1, privileged=False)
    try:
        raw=env.reset()
        view=AgentEnvView(env)
        for t in range(256):
            rng=torch.get_rng_state()
            a=agent(raw,view)
            torch.set_rng_state(rng)
            b=reference(raw,view)
            assert a.keys()==b.keys() and agent.mem.ticks==t
            for k in a:np.testing.assert_array_equal(a[k],b[k])
            raw,_,done,_=env.step(a)
            if done:break
    finally:
        env.close()
env=MockSurviveEnv(seed=47,action_repeat=1,privileged=False)
day=DaytimeScript()
try:
    raw=env.reset()
    view=AgentEnvView(env)
    for i in range(24000):
        act=day(raw,view)
        assert day.pending in ('chop','turn_right','forward_jump','forward','craft_planks',
                               'craft_stick','craft_table','look_level','sneak','noop')
        raw,_,done,info=env.step(act)
        if done:break
    assert done
    print('DAYTIME_OK',i+1)
finally:
    env.close()
assert not Path('runs').exists()
print('CLEAN_V15_OK')
