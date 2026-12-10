"""Raw capture helpers. No MineRL import, environment creation or reset at import time."""
import os,json,hashlib
from pathlib import Path
import numpy as np
from .record import plain, digest
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.features import MEAT_ITEMS

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w', encoding='utf8', newline='\n') as f:
        json.dump(plain(value), f, ensure_ascii=False, allow_nan=False, sort_keys=True)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(str(temp), str(path))

def write_npz(path, **values):
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f, **values); f.flush(); os.fsync(f.fileno())
    os.replace(str(temp), str(path))

def append(path, value):
    with Path(path).open('a',encoding='utf8',newline='\n') as f:
        f.write(json.dumps(plain(value),ensure_ascii=False,allow_nan=False)+'\n')
        f.flush(); os.fsync(f.fileno())

def observed_factory(packet):
    from mc_rl.privileged import _build_handlers
    from survive_day.survive_specs import SurviveDayEnvSpec, require_java8
    from survive_day.wrappers import SurviveDayWrapper
    from survive_day.constants import MAX_EPISODE_STEPS
    grid, entities, ray = _build_handlers()
    class Entities(entities):
        def from_hero(self, info):
            # Raw identity/health only feeds the evidence recorder, never the teacher API.
            packet.clear()
            packet.update(entities=plain(info.get('priv_entities', [])),
                          line_of_sight=plain(info.get('LineOfSight', {})))
            return super().from_hero(info)
    class Spec(SurviveDayEnvSpec):
        def create_observables(self):
            return super().create_observables()+[grid(), Entities(), ray()]
    def factory(seed):
        require_java8()
        return SurviveDayWrapper(Spec(world_seed=seed,resolution=(64,64)).make(),
                                 action_repeat=8,strip_reward=False,max_episode_steps=MAX_EPISODE_STEPS)
    return factory

class Tap:
    def __init__(self, base, folder, packet):
        self.base, self.folder, self.packet = base, folder, packet
        self.last_info = {}; self.n = 0
    def __getattr__(self, name): return getattr(self.base,name)
    def reset(self):
        raw=self.base.reset();self.last_info={};return raw
    def step(self, action):
        raw,reward,done,info=self.base.step(action)
        self.last_info=info
        # Every returned substep survives a later failure inside a multi-step macro.
        prefix=self.folder/'substeps'/('%06d'%self.n);prefix.parent.mkdir(exist_ok=True)
        write_npz(prefix.with_suffix('.npz'),pov=np.asarray(raw['pov']))
        write_json(prefix.with_suffix('.json'),dict(raw={k:plain(v) for k,v in raw.items() if k!='pov'},
                    info=info,packet=self.packet,action=action))
        self.n+=1
        if 'survival_steps' not in info:raise ValueError('missing measured survival_steps')
        return raw,reward,done,info
    def close(self):return self.base.close()

class Capture(TaskEnv):
    def __init__(self,kind,folder,teacher,packet=None):
        self.folder=folder;self.packet=packet if packet is not None else {}
        base=observed_factory(self.packet) if kind=='minerl' else make_base_factory('mock',action_repeat=8)
        super().__init__(lambda seed:Tap(base(seed),folder,self.packet),action_repeat=8,record=True,expert=teacher)
    def _record(self,raw,macro,reward,newly):
        super()._record(raw,macro,reward,newly)
        if raw is None:return
        self.trace[-1].update(state=plain(self.state),standard=plain({k:raw[k] for k in
            ('inventory','equipped_items','life_stats','location_stats') if k in raw}),
            clock='reset_zero' if macro=='reset' else 'survival_steps',
            base_info=plain(self.base.last_info),diagnostic=plain(dict(priv=self.priv,packet=self.packet)),
            meat_counts={k:float(self.state[k]) for k in MEAT_ITEMS})
    def persist_boundary(self,obs):
        n=len(self.trace)-1;p=self.folder/'boundaries'/('%06d'%n);p.parent.mkdir(exist_ok=True)
        write_npz(p.with_suffix('.npz'),**obs)
        write_json(p.with_suffix('.json'),self.trace[-1])

def finalize(folder, metadata):
    boundaries=[]; traces=[]
    for p in sorted((folder/'boundaries').glob('*.npz')):
        if not p.with_suffix('.json').exists():break
        if int(p.stem)!=len(boundaries):raise ValueError('noncontiguous durable boundary')
        with np.load(p,allow_pickle=False) as a:boundaries.append({k:a[k] for k in a.files})
        traces.append(json.loads(p.with_suffix('.json').read_text(encoding='utf8')))
    intents=[json.loads(s) for s in (folder/'dispatch.jsonl').read_text(encoding='utf8').splitlines()] if (folder/'dispatch.jsonl').exists() else []
    n=max(0,len(boundaries)-1)
    if len(intents)<n:raise ValueError('boundary without dispatch journal')
    # At most one precharged macro can be interrupted without a resulting macro boundary.
    if len(intents)>n+1:raise ValueError('unaccounted action attempts')
    actions=[]
    for i,a in enumerate(intents[:n]):
        a=dict(a,tick_after=traces[i+1]['ticks']);actions.append(a)
    if boundaries:
        write_npz(folder/'boundaries.npz',**{k:np.stack([o[k] for o in boundaries]) for k in ('pov','vec','mask')})
        write_npz(folder/'actions.npz',**{k:np.stack([o[k] for o in boundaries[:-1]]) if n else
                    np.empty((0,)+boundaries[0][k].shape,dtype=boundaries[0][k].dtype) for k in ('pov','vec','mask')},
                    labels=np.asarray([a['action'] for a in actions],dtype=np.int64))
    write_json(folder/'trace.json',dict(metadata,trace=traces,actions=actions,
               pending_dispatch=intents[n:],completed_actions=n,has_initial_boundary=bool(boundaries)))
    files=[dict(path=p.relative_to(folder).as_posix(),size_bytes=p.stat().st_size,sha256=digest(p))
           for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='recording_manifest.json' and p.suffix!='.tmp']
    write_json(folder/'recording_manifest.json',dict(files=files))
    return n,len(intents)-n
