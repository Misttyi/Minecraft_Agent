"""Validate V2 source boundaries, eligibility, split isolation and preparation artifacts."""
import argparse,copy,json,hashlib
from pathlib import Path
import numpy as np
from mc_rl.features import vectorize,MEAT_ITEMS,vector_size,snapshot
from mc_rl.macros import MACROS,NUM_MACROS,action_mask
from mc_rl.tasks import TASK_INDEX,TASKS
from .record import H,ROOT,OUT,digest

def check(x,msg):
 if not x:raise ValueError(msg)
def lines(p):return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()]
def validate_windows(windows,annotations):
 sides={}
 for w in windows:
  check(sides.setdefault(w['world_id'],w['split'])==w['split'],'cross-side world')
  check(0<=w['start']<w['stop'],'window bounds')
  aa=annotations[w['source']]
  check(w['stop']<=len(aa),'window beyond source')
  for i in range(w['start'],w['stop']):
   check(aa[i]['eligibility']=='candidate' and not aa[i]['setup'],'teacher_only or uncertain or setup in student candidate')

def validate_record(folder):
 manifest=json.loads((folder/'recording_manifest.json').read_text(encoding='utf8'))
 for r in manifest['files']:
  p=folder/r['path'];check(p.stat().st_size==r['size_bytes'] and digest(p)==r['sha256'],'recording SHA')
 with np.load(folder/'actions.npz',allow_pickle=False) as a: data={k:a[k] for k in a.files}
 with np.load(folder/'boundaries.npz',allow_pickle=False) as a: bounds={k:a[k] for k in a.files}
 meta=json.loads((folder/'trace.json').read_text(encoding='utf8'));validate_arrays(data,bounds,meta)
 return data,bounds,meta

def validate_arrays(d,b,m):
 n=len(d['labels']);check(set(d)=={'pov','vec','mask','labels'},'four keys')
 for key,shape,dtype in [('pov',(n,64,64,3),'uint8'),('vec',(n,67),'float32'),('mask',(n,33),'bool'),('labels',(n,),'int64')]:
  check(d[key].shape==shape and d[key].dtype==np.dtype(dtype),'array shape/dtype')
 check(np.isfinite(d['vec']).all(),'nonfinite')
 check(((d['labels']>=0)&(d['labels']<33)).all(),'label range')
 check(d['mask'][np.arange(n),d['labels']].all(),'masked label')
 check(len(m['trace'])==n+1 and len(m['actions'])==n,'N+1 boundaries')
 check(m['world_id']=='minerl:'+str(m['seed']),'world identity')
 for k in ('pov','vec','mask'):
  check(b[k].shape==(n+1,)+d[k].shape[1:] and b[k].dtype==d[k].dtype,'boundary shape/dtype')
  check(np.array_equal(d[k],b[k][:-1]),'pre-frame offset')
 for i,r in enumerate(m['trace']):
  st=r['state'];check(all(k in st for k in MEAT_ITEMS),'missing meat inventory')
  standard=snapshot(r['standard'])
  for key in (*MEAT_ITEMS,'hand','life','food','air'):
   check(standard[key]==st[key],'standard inventory/hand/life mismatch')
  check(np.array_equal(b['vec'][i],vectorize(st,TASK_INDEX[m['task']],len(TASKS))),'state vector mismatch')
  check(np.array_equal(b['mask'][i],action_mask(st)),'pre-mask mismatch')
  if not i:check(r['macro']=='reset','initial reset');continue
  a=m['actions'][i-1];prev=m['trace'][i-1]
  check(r['macro']!='reset','cross-reset recording')
  check(a['step']==i-1 and a['tick_before']==prev['ticks'] and a['tick_after']==r['ticks'] and r['ticks']>prev['ticks'],'post-state offset')
  check(a['action']==int(d['labels'][i-1]) and MACROS[a['action']]==r['macro'],'action alignment')

def main(root):
 check(vector_size()==67 and NUM_MACROS==33,'runtime layout')
 d,b,m=validate_record(H/'mock')
 windows=lines(root/'windows.jsonl');episodes=lines(root/'episodes.jsonl')
 check(not any('mock' in p for side in ('train','validation') for p in (root/(side+'.txt')).read_text(encoding='utf8').splitlines()),'mock entered student lists')
 registry=json.loads((H/'world_registry.json').read_text(encoding='utf8'))['reserved'];plan=lines(root/'collection_plan.jsonl')
 check(len({r['seed'] for r in plan})==len(plan)==24,'duplicate allocation')
 check(sum(p['budget']['proposed_resets'] for p in plan)==24,'reset proposal')
 restoration=H/'restoration/owner_registration.json'
 if restoration.exists() and json.loads(restoration.read_text(encoding='utf8')).get('status')=='applied_at_closed_world_boundary':
  baseline=json.loads((H/'restoration/baseline/ledger.json').read_text(encoding='utf8'));used={a['seed'] for a in baseline['attempts'].values()}
  check(baseline['reserved_macros']+sum(p['budget']['proposed_macro_decisions'] for p in plan if p['seed'] not in used)<=48000,'restored remaining macro proposal')
  old={p['seed']:p for p in lines(H/'restoration/baseline/collection_plan.jsonl')}
  check(all((p['split'],p['world_id'])==(old[p['seed']]['split'],old[p['seed']]['world_id']) for p in plan),'restoration changed world side')
  check(all(p==old[p['seed']] for p in plan if p['seed'] in used),'restoration rewrote completed plan rows')
 else:
  check(sum(p['budget']['proposed_macro_decisions'] for p in plan)==48000,'macro proposal')
 wall_revision=H/'restoration/wall_reallocation_proposal.json'
 if wall_revision.exists() and json.loads(wall_revision.read_text(encoding='utf8')).get('status')=='applied_at_closed018':
  wall=json.loads(wall_revision.read_text(encoding='utf8'))
  old_wall={p['seed']:p for p in lines(H/'restoration/collection_plan_before_wall_reallocation.jsonl')}
  check(sum(p['budget']['proposed_wall_seconds'] for p in plan if p['seed'] in wall['seeds'])==wall['remaining_plan_seconds'],'remaining wall proposal sum')
  check(wall['remaining_plan_seconds']+wall['reserve_finalization_seconds']<=wall['available_wall_seconds_at_application'],'wall reallocation exceeded remaining original budget')
  check(all(p==old_wall[p['seed']] for p in plan if p['seed'] not in wall['seeds']),'wall reallocation changed used worlds')
 else:
  check(sum(p['budget']['proposed_wall_seconds'] for p in plan)==28800,'wall proposal')
 registration=json.loads((H/'registration.json').read_text(encoding='utf8'))
 if registration['status']!='confirmed':
  check(registration['actual_limits'] is None and not episodes and not windows and not lines(H/'attempts.jsonl'),'unregistered real collection')
 for p in plan:check(str(p['seed']) not in registry and p['world_id']=='minerl:'+str(p['seed']),'reserved seed')
 failures=[]
 def reject(name,fn):
  try:fn()
  except ValueError as e:failures.append(dict(name=name,rejected=True,error=str(e)));return
  raise AssertionError('negative accepted: '+name)
 valid=[dict(world_id='minerl:720100',split='train',source='test',start=0,stop=1)]
 annotations={'test':[dict(eligibility='candidate',setup=False)]}
 validate_windows(valid,annotations)
 reject('cross_side_world',lambda:validate_windows(valid+[dict(valid[0],split='validation')],annotations))
 dd=copy.deepcopy(d);dd['mask'][0,dd['labels'][0]]=False
 reject('masked_label',lambda:validate_arrays(dd,b,m))
 mm=copy.deepcopy(m);mm['actions'][0]['tick_after']+=1
 reject('post_state_offset',lambda:validate_arrays(d,b,mm))
 reject('teacher_only_candidate',lambda:validate_windows(valid,{'test':[dict(eligibility='teacher_only',setup=False)]}))
 reject('setup_candidate',lambda:validate_windows(valid,{'test':[dict(eligibility='candidate',setup=True)]}))
 reject('uncertain_candidate',lambda:validate_windows(valid,{'test':[dict(eligibility='uncertain',setup=False)]}))
 mm=copy.deepcopy(m);mm['trace'][1]['macro']='reset'
 reject('cross_reset',lambda:validate_arrays(d,b,mm))
 ledger=json.loads((H/'mock/ledger.json').read_text(encoding='utf8'));check(ledger['reserved_macros']==ledger['observed_macros']==ledger['macro_limit']==len(d['labels']),'mock cap')
 result=dict(status='diagnostic_checks_passed',mock_actions=len(d['labels']),boundaries=len(m['trace']),negatives=failures)
 if registration['status']=='confirmed' and (H/'live_accounting/ledger.json').exists():
  from .verify_live import verify_live
  result.update(verify_live(root))
 print(json.dumps(result))
 # Audit every new recorder fixture, including failed resets with no usable boundaries.
 runtime_records=0
 for path in sorted((H/'runtime_mock').glob('*/[0-9]*_*/recording_manifest.json')):
  folder=path.parent
  recorded=json.loads((folder/'trace.json').read_text(encoding='utf8'))
  for row in json.loads(path.read_text(encoding='utf8'))['files']:
   source=folder/row['path']
   check(source.stat().st_size==row['size_bytes'] and digest(source)==row['sha256'],'runtime raw SHA mismatch')
  check(recorded['kind']=='mock' and recorded['split']=='diagnostic','runtime mock entered real side')
  if (folder/'source_snapshot').exists():
   for rel,sha in recorded['source_hashes'].items():
    check(digest(folder/'source_snapshot'/rel)==sha,'source snapshot mismatch')
  if recorded['has_initial_boundary']:validate_record(folder)
  else:check(not recorded['actions'],'actions without initial observation')
  check(all(a['eligibility']=='diagnostic' for a in recorded['actions']),'mock candidate')
  runtime_records+=1
 print(json.dumps(dict(runtime_mock_records_verified=runtime_records)))
 for revision_manifest in sorted(H.glob('revision*_mock/recording_manifest.json')):
  _,_,revision_mock=validate_record(revision_manifest.parent)
  check(revision_mock['kind']=='mock' and revision_mock['split']=='diagnostic','revision mock side')
  check(all(a['eligibility']=='diagnostic' for a in revision_mock['actions']),'revision mock candidate')
  if (revision_manifest.parent/'source_snapshot').exists():
   for rel,sha in revision_mock['source_hashes'].items():
    check(digest(revision_manifest.parent/'source_snapshot'/rel)==sha,'revision source snapshot mismatch')
  print(json.dumps(dict(revision_mock=revision_manifest.parent.name,actions_verified=len(revision_mock['actions']))))
 manifest=root/'package_manifest.json'
 if manifest.exists():
  from .manifest import verify
  verify()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='runs/demo/phase0_v2_supplement');a=p.parse_args();main(ROOT/a.root)
