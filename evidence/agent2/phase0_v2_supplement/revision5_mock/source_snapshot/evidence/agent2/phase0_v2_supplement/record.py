"""Diagnostic recorder for V2 preparation. Real reset is gated before environment creation."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from mc_rl.task_env import TaskEnv,make_base_factory
from mc_rl.features import MEAT_ITEMS
from mc_rl.macros import MACROS
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
OUT=ROOT/'runs/demo/phase0_v2_supplement'
def plain(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,np.generic):return v.item()
 if isinstance(v,dict):return {k:plain(x) for k,x in v.items()}
 if isinstance(v,(tuple,list)):return [plain(x) for x in v]
 return v
def put(p,v):
 p.parent.mkdir(parents=True,exist_ok=True)
 temp=p.with_suffix(p.suffix+'.tmp')
 temp.write_text(json.dumps(plain(v),ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
 temp.replace(p)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check_registration():
 r=json.loads((H/'registration.json').read_text())
 if r['status']!='confirmed' or not r.get('actual_limits') or not r.get('entrypoint') or not r.get('confirmation_reference'):
  raise RuntimeError('REAL_START_BLOCKED: recording entrypoint and actual budget are not registered by project owner')
 # This diagnostic implementation intentionally cannot spend a newly granted budget.
 raise RuntimeError('REAL_START_BLOCKED: approved real controller must be implemented and verified before reset')
class Captured(TaskEnv):
 def _record(self,raw,macro,reward,newly):
  super()._record(raw,macro,reward,newly)
  if raw is not None:
   self.trace[-1].update(state=plain(self.state),standard=plain({k:raw[k] for k in ('inventory','equipped_items','life_stats','location_stats') if k in raw}),clock='TaskEnv_measured',meat_counts={k:float(self.state[k]) for k in MEAT_ITEMS})
def record(seed=720100,cap=8,folder=None):
 folder=folder or H/'mock'
 if folder.exists():raise ValueError('refuse to overwrite recording')
 folder.mkdir(parents=True)
 ledger=dict(kind='mock',split='diagnostic',reset_attempts=1,reserved_macros=0,observed_macros=0,macro_limit=cap,real_reset_attempts=0,status='reserved')
 put(folder/'ledger.json',ledger)
 env=Captured(make_base_factory('mock',action_repeat=8),record=True,action_repeat=8)
 data={k:[] for k in ('pov','vec','mask','labels')}; boundaries=[]; actions=[]
 try:
  obs=env.reset('survive_day',seed);boundaries.append(obs)
  for i in range(cap):
   # Fixed scan depends only on public decision count. It is a diagnostic driver,
   # not an expert demonstration or a substitute for the survival TODO.
   name=('look_level','turn_right_big','forward','forward_jump')[i%4];label=MACROS.index(name)
   if not obs['mask'][label]:raise ValueError('illegal mock label')
   ledger['reserved_macros']+=1;put(folder/'ledger.json',ledger)
   for k in ('pov','vec','mask'):data[k].append(obs[k].copy())
   data['labels'].append(label)
   before=int(env.mem.ticks);obs,_,done,info=env.step(label);boundaries.append(obs)
   actions.append(dict(step=i,tick_before=before,tick_after=int(env.mem.ticks),action=label,macro=name,eligibility='diagnostic',basis='fixed_public_step_counter',evidence_frames=[i],setup=False))
   ledger['observed_macros']+=1
   if done:break
  ledger['status']='macro_limit' if len(actions)==cap else 'episode_end'
 finally:
  env.close();put(folder/'ledger.json',ledger)
 np.savez_compressed(folder/'actions.npz',**{k:np.asarray(v,dtype=np.int64 if k=='labels' else None) for k,v in data.items()})
 np.savez_compressed(folder/'boundaries.npz',**{k:np.stack([o[k] for o in boundaries]) for k in ('pov','vec','mask')})
 put(folder/'trace.json',dict(seed=seed,world_id='minerl:'+str(seed),split='diagnostic',task='survive_day',kind='mock',action_repeat=8,official_commit='3add573f62ec1aad576012ef38c02cc73bac0edb',collector_sha256=digest(Path(__file__)),teacher='fixed_diagnostic_driver',trace=env.trace,actions=actions))
 put(folder/'recording_manifest.json',dict(files=[dict(path=p.name,size_bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(folder.iterdir()) if p.is_file()]))
 print(json.dumps(ledger))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--kind',choices=['mock','minerl'],required=True);p.add_argument('--seed',type=int,default=720100);p.add_argument('--limit',type=int,default=8);a=p.parse_args()
 if a.kind=='minerl':check_registration()
 if not 1<=a.limit<=32:raise ValueError('mock limit 1..32')
 record(a.seed,a.limit)
