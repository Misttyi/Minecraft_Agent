"""Separate real task recording. No hook on the official evaluate(agent) run."""
import argparse
import json
from pathlib import Path
import random
import numpy as np
import torch
from mc_rl.agent4_v15 import load_agent, resolution, SHA256, ROUTES
from mc_rl.features import snapshot
from mc_rl.task_env import RECORD_KEYS
from mc_rl.tasks import TaskTracker, get_task
from mc_rl.render import render_replay, save_replay
from survive_day.eval import AgentEnvView, make_env


def capture(seed, rng):
    name = 'craft'
    path = Path('results/replay')/f'{name}_{seed}.html'
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    agent = load_agent(name)
    size = resolution(name)
    task = get_task(name)
    tracker = TaskTracker(task)
    torch.manual_seed(rng)
    np.random.seed(rng)
    random.seed(rng)
    frames, trace = [], []
    env = make_env(seed, action_repeat=1, strip_reward=True, resolution=(size,size))
    try:
        raw = env.reset()
        view = AgentEnvView(env)
        prev, start, tick, done, alive = 'reset', 0, 0, False, True
        while True:
            final = done or not alive or tick >= task.horizon
            action = agent(raw, view, terminal=final)
            row = agent.last_transition
            st = snapshot(raw, agent.mem)
            st['alive'] = float(alive)
            reward, events = 0., []
            if tick == 0:
                tracker.start(st,agent.mem)
            elif final or row is not None:
                assert tick == agent.mem.ticks
                reward, events = tracker.update(st, prev, tick-start, final=final)
                if not final and task.stop_on_success and tracker.complete:
                    final = True
                    extra, end = tracker.update(st, 'noop', 0, final=True)
                    reward += extra
                    events += end
            frame = {key:st.get(key) for key in RECORD_KEYS}
            frame.update(ticks=tick,macro=prev,reward=round(float(reward),3),newly=list(events),score=tracker.score)
            trace.append(frame)
            frames.append(raw['pov'].copy())
            if final:
                break
            if row is not None:
                assert row.course[row.action] and row.effective[row.action]
                start, prev = tick, agent.pending
            raw, _, done, info = env.step(action)
            if 'error' in info:
                raise RuntimeError(info['error'])
            tick += 1
            assert tick == info['survival_steps']
            alive = bool(info['alive']) and float(info['life'])>0
    finally:
        env.close()
    episode = dict(tracker.summary(), died=not alive, survival_steps=tick,
                   controller=ROUTES[name], pov_size=size, rng=rng, action_repeat=1,
                   weight_sha256=SHA256, frames=len(frames), seed=seed)
    if not alive:
        episode['death_cause']='other'
    assert len(frames)==tick+1
    data = json.loads(json.dumps(dict(episode=episode,seed=seed,trace=trace),default=float))
    npz = save_replay('evidence/agent1', path.stem, dict(data,frames=np.stack(frames)))
    render_replay(npz, str(path), max_frames=len(frames))
    Path(npz).with_suffix('.json').write_text(json.dumps(data['episode'],indent=2),encoding='utf8')
    print(path, data['episode'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=83)
    parser.add_argument('--rng',type=int,default=44717)
    args = parser.parse_args()
    capture(args.seed,args.rng)
