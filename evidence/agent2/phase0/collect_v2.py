"""Single-instance Phase 0 recorder (Linux). Persistent reservations precede every reset and step."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
from evidence.agent2.collect import extras, observed_factory
from evidence.agent2.phase0.common import HERE, OUT, ROOT, forbidden, rows
from mc_rl.expert import Expert
from mc_rl.macros import MACROS
from mc_rl.privileged import grid_index, HOSTILES
from mc_rl.render import save_replay
from mc_rl.task_env import TaskEnv, make_base_factory

REAL = OUT / 'raw/live'
PLAN = OUT / 'collection_plan.jsonl'


def commit(path, state):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8') as f:
        json.dump(state, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run(kind, seed, folder):
    real = kind == 'minerl'
    if real and folder.resolve() != REAL.resolve():
        raise ValueError('real ledger and output location are fixed')
    if not real and (folder.resolve() == REAL.resolve() or OUT in folder.resolve().parents):
        raise ValueError('mock output must be separate from the real package')
    plans = [p for p in rows(PLAN) if p.get('source') == 'phase0_live' and p['seed'] == seed]
    if len(plans) != 1 or seed in forbidden():
        raise ValueError('seed not allocated exactly once')
    p = plans[0]
    if p['split'] != ('validation' if seed % 2 else 'train'):
        raise ValueError('split mismatch')
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'run.lock').open('a') as lock:
        return locked_run(lock, kind, real, seed, folder, p)


def locked_run(lock,kind,real,seed,folder,p):
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    journal = folder/'ledger.json'
    state = json.loads(journal.read_text()) if journal.exists() else dict(start=time.time(), attempts={})
    attempts = state['attempts']
    if str(seed) in attempts or len(attempts) >= (16 if real else 1):
        raise ValueError('reset already reserved or launch cap reached')
    remaining = int(state['start'] + 14400 - time.time())
    if remaining <= 0:
        raise ValueError('wall clock cap')
    def expire(*_):
        raise TimeoutError('wall clock cap')
    signal.signal(signal.SIGALRM, expire)
    signal.alarm(remaining)
    limit = p['budget']['macros'] if real else 4
    row = dict(seed=seed, task=p['task'], split=p['split'] if real else 'diagnostic', kind=kind,
               started=time.time(), reserved_macros=0, observed_ticks=0, status='reset_reserved')
    attempts[str(seed)] = row
    commit(journal, state)
    ids = []
    packet = []
    def raw(info):
        ids[:] = [dict(id=str(e['id']), name=e['name'], life=float(e['life']),
                       x=float(e['x']), y=float(e['y']), z=float(e['z']))
                  for e in info.get('priv_entities', []) if e.get('id') and e.get('life') is not None
                  and e['name'] in HOSTILES]
    env = None
    try:
        factory = observed_factory(packet, raw) if real else make_base_factory('mock')
        env = TaskEnv(factory, expert=Expert(seed), record=True)
        obs = env.reset(row['task'], seed)
        def frame():
            data = extras(env, packet)
            grid = (env.priv or {}).get('grid')
            if grid is not None:
                for key, h in [('ground', -1), ('foot', 0), ('head', 1)]:
                    data[key] = int(grid[grid_index(0, h, 0)])
            data['hostile_entities'] = list(ids)
            return data
        env.trace[-1].update(frame())
        ds = {k:[] for k in ('labels','vec','mask','pov')}
        retreat = 0
        threat = None
        approach_id = None
        approach_steps = 0
        done = False
        while not done and row['reserved_macros'] < limit and sum(a['reserved_macros'] for a in attempts.values()) < 12000:
            name = env.expert.act(env.state, env.priv, env.mem, env.tracker)
            intent = None
            st = env.state
            def distance(e):
                return math.hypot(e['x']-st['x'], e['z']-st['z'])
            near = min(ids, key=distance) if ids else None
            if row['task']=='combat' and not retreat and near and distance(near)<=4 and abs(near['y']-st['y'])<=3:
                if approach_id != near['id']:
                    approach_id, approach_steps = near['id'], 0
                # A short guarded engagement, then withdraw. A swing is never evidence of damage.
                if (near['name'] in ('Zombie','Skeleton','Spider') and st['hand']=='wooden_sword'
                    and st['life']>=12 and approach_steps<8 and not any(
                        r.get('corrective_intent')=='engage' and r['macro']=='attack' for r in env.trace[-4:])):
                    name = env.expert.fight(st, env.priv)
                    intent = 'engage'
                    approach_steps += 1
                else:
                    retreat = 18
                    approach_steps = 0
                    threat = near
            if retreat:
                current = next((e for e in ids if e['id']==threat['id']),threat)
                yaw = math.degrees(math.atan2(current['x']-st['x'], st['z']-current['z']))
                name = env.expert._turn_towards(st,yaw) or 'sprint_jump'
                intent='retreat'
                retreat -= 1
            index=MACROS.index(name)
            if not obs['mask'][index]:
                raise ValueError('illegal teacher action: '+name)
            for key in ('pov','mask','vec'):
                ds[key].append(obs[key].copy())
            ds['labels'].append(index)
            row['reserved_macros']+=1
            row['status']='stepping'
            commit(journal,state)
            obs,_,done,info=env.step(index)
            row['observed_ticks']=env.mem.ticks
            env.trace[-1].update(frame(), corrective_intent=intent,
                                 threat_id=threat['id'] if intent=='retreat' else None)
            if row['reserved_macros'] % 250 == 0:
                print(seed,row['reserved_macros'],row['observed_ticks'],flush=True)
        stem=f"{row['task']}_{seed}"
        row.update(status='episode_end' if done else 'macro_limit',observed_actions=len(ds['labels']))
        ep=dict(info.get('episode',env.episode_summary(env.state['alive']<.5)),
                teacher_sha256=hashlib.sha256((ROOT/'mc_rl/expert.py').read_bytes()).hexdigest(),
                collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                recording_stop=row['status'])
        np.savez_compressed(folder/(stem+'.npz'),**{k:np.stack(v) for k,v in ds.items()})
        save_replay(str(folder),stem,dict(trace=env.trace,frames=np.stack(env.frames),episode=ep,seed=seed))
    except BaseException as e:
        row.update(status='failed',error=repr(e))
        raise
    finally:
        row['ended']=time.time()
        commit(journal,state)
        if env is not None:
            env.close()
        signal.alarm(0)
    print(row, flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=['minerl','mock'])
    parser.add_argument('seed',type=int)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    run(args.kind,args.seed,args.output or (REAL if args.kind=='minerl' else HERE/'mock_check'))
