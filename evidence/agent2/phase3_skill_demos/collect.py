"""Natural worlds only. One invocation = one reserved reset. No policy import."""
import argparse, gzip, hashlib, json, os, time, shutil
from pathlib import Path
import numpy as np
from mc_rl import privileged as pr
from mc_rl.task_env import TaskEnv
from mc_rl.macros import MACROS, expand
from .register import D, digest

packet = {}
def tap():
    # Preserve the unquantized UUID/health and item type before the stock 5-column translation.
    original=pr._build_handlers
    def build():
        grid,table,ray=original()
        class Capture(table):
            def from_hero(self,info):
                packet.clear()
                packet.update(entities=info.get('priv_entities') or [],los=info.get('LineOfSight'),
                              torches=[i for i,v in enumerate(info.get('priv_grid') or []) if v=='torch'])
                return super().from_hero(info)
        return grid,Capture,ray
    pr._build_handlers=build
    for code,key in enumerate(['log','log2','coal','cobblestone','leather','wool','feather','torch'],17):
        assert code not in pr.ENTITY_NAMES and key not in pr.ENTITY_CODES
        pr.ENTITY_NAMES[code]=key
        pr.ENTITY_CODES[key]=code

def encode(x):
    return json.dumps(x,default=lambda v:v.tolist(),sort_keys=True,allow_nan=False,separators=(',',':'))
def store(path,x):
    tmp=path.with_suffix('.part')
    tmp.write_text(encode(x)+'\n')
    tmp.replace(path)
def reserve(a):
    plan=json.loads((D/'protocol.json').read_text())
    for path,h in plan['sources'].items():
        assert digest(path)==h,path
    w=plan['roster'][a.slot-1]
    root=D/'raw'
    root.mkdir(exist_ok=True)
    folder=root/str(w['seed'])
    import fcntl
    with (root/'.reserve').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        prior=[json.loads(p.read_text()) for p in root.glob('*/receipt.json')]
        assert len(prior)<24 and sum(int(x.get('started_actions',True)) for x in prior)<16
        assert sum(x['decisions'] if x['closed'] else x['cap'] for x in prior)+a.cap<=8000
        assert 1<=a.slot<=24 and a.cap>0
        folder.mkdir()
        w.update(task=a.task,cap=a.cap,closed=False,reset_requested=time.time(),decisions=0,ticks=0,
                 controlled=False,source='MineRL-0.4.4',collector=digest(__file__))
        store(folder/'receipt.json',w)
    return folder,w

def collect(a,env):
    out,w=reserve(a)
    shutil.copyfile(__file__,out/'collector.py.txt')
    frames=[]
    def boundary(obs):
        assert env.priv is not None and obs['pov'].shape==(64,64,3)
        frames.append(dict(**{k:v.copy() for k,v in obs.items()},grid=env.priv['grid'].copy()))
        return dict(state=env.state,ray=env.priv['ray'],packet=dict(packet),
            pov_sha256=hashlib.sha256(obs['pov'].tobytes()).hexdigest())
    try:
        obs=env.reset(a.task,w['seed'])
        initial=boundary(obs)
        assert not any(env.state[k] for k in ('coal','torch','meat','wooden_sword','wooden_pickaxe'))
        store(out/'spawn.json',initial)
        print('spawn',w,initial['state'],initial['packet']['entities'][:6],flush=True)
        if a.near:
            dist=env.priv.get('nearest_animal')
            if dist is None or dist>a.near:
                w.update(started_actions=False,closed=True,reason='screen',screen_radius=a.near)
                np.savez_compressed(out/'frames.npz',**frames[0])
                store(out/'receipt.json',w)
                return False
        if a.wait:
            while not (out/'go').exists():
                time.sleep(1)
            if (out/'go').read_text().strip()=='skip':
                w.update(started_actions=False,closed=True,reason='screen')
                np.savez_compressed(out/'frames.npz',**frames[0])
                store(out/'receipt.json',w)
                return
        from .expert import Teacher
        shutil.copyfile(D/'expert.py',out/'expert.py.txt')
        w.update(started_actions=True,teacher=digest(out/'expert.py.txt'))
        store(out/'receipt.json',w)
        t=Teacher(w['seed'])
        t.reset(env.task)
        with (out/'trace.jsonl').open('x',buffering=1) as f:
            for i in range(a.cap):
                action,meta=t.decide(env,packet)
                label=MACROS.index(action)
                assert obs['mask'][label],(action,env.state)
                prev=env.state
                obs,_,done,info=env.step(label)
                assert info['macro']==action
                after=boundary(obs)
                row=dict(step=i,action=action,meta=meta,after=after,newly=info['newly'],done=done,
                         tick_before=int(prev['ticks']),tick_after=env.mem.ticks)
                f.write(encode(row)+'\n')
                w.update(decisions=i+1,ticks=env.mem.ticks)
                if info['newly'] or i%25==0 or action in ('attack','craft_torch','place_torch','eat'):
                    print(i,env.mem.ticks,action,meta['intent'],env.state['food'],env.state['meat'],info['newly'],flush=True)
                    store(out/'receipt.json',w)
                if done:
                    reason='death' if not env.state['alive'] else 'horizon' if info['truncated'] else 'complete' if env.tracker.complete else 'environment'
                    break
                if a.task=='hunt' and env.state['meat']:
                    reason='stop_after_pickup'
                    break
            else:
                reason='cap'
        if not done:
            env.tracker.update(env.state,'noop',0,None,final=True)
        np.savez_compressed(out/'frames.npz',**{k:np.stack([x[k] for x in frames]) for k in frames[0]})
        with gzip.open(out/'trace.jsonl.gz','wb') as dst:
            dst.write((out/'trace.jsonl').read_bytes())
        w.update(closed=True,reason=reason,summary=env.episode_summary(not env.state['alive']),
            points={m.key:[env.tracker.done.get(m.key),m.points if m.key in env.tracker.done else 0] for m in env.task.milestones},
            ended=time.time())
        store(out/'receipt.json',w)
        print('closed',w,flush=True)
        return True
    except Exception:
        print('interrupted',w,flush=True)
        raise

def run(a):
    assert Path('/.dockerenv').exists()
    tap()
    def factory(seed):
        base=pr.make_privileged_env(seed)
        base.set_seed=lambda s:pr.set_world_seed(base,s)
        return base
    env=TaskEnv(factory)
    try:
        for slot in [a.slot]+a.reserve:
            a.slot=slot
            if collect(a,env): break
    finally:
        env.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('slot',type=int)
    p.add_argument('task',choices=['hunt','eat','torch'])
    p.add_argument('cap',type=int)
    p.add_argument('--wait',action='store_true')
    p.add_argument('--near',type=int)
    p.add_argument('--reserve',nargs='*',default=[],type=int)
    run(p.parse_args())
