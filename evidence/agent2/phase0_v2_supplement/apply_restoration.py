"""Activate the owner's restored original budget without resetting any accounting."""
import copy,json,subprocess,time
from .record import H,OUT,ROOT,digest
from .runtime import Lock,read,source_hashes,limits_ok
from .live_io import write_json

def main():
 if (H/'batch_collect.lock').exists():raise RuntimeError('batch still active')
 q=read(H/'restoration/owner_registration.json');limits_ok(q['actual_limits'])
 if q['status']!='registered_pending_tested_source_activation':raise RuntimeError('already applied')
 with Lock(H/'live_accounting/active.lock'):
  lp=H/'live_accounting/ledger.json';l=read(lp);r=read(H/'registration.json');old=read(H/'restoration/baseline/ledger.json')
  assert l==old and all(a.get('ended') is not None for a in l['attempts'].values())
  assert l['started']==q['original_clock'] and time.time()<l['started']+q['actual_limits']['wall_seconds']
  before=source_hashes();assert l['source_hashes']==r['source_hashes']==before
  protected=copy.deepcopy({k:l[k] for k in ('started','reserved_macros','attempts')})
  candidate=H/'controller_revision11.py';rel=candidate.relative_to(ROOT).as_posix()
  commit=subprocess.check_output(['git','log','-1','--format=%H','--',rel],text=True).strip()
  assert subprocess.check_output(['git','show',commit+':'+rel])==candidate.read_bytes()
  plan=[json.loads(s) for s in (H/'restoration/collection_plan_candidate.jsonl').read_text().splitlines()]
  previous={p['seed']:p for p in [json.loads(s) for s in (OUT/'collection_plan.jsonl').read_text().splitlines()]}
  used={a['seed'] for a in l['attempts'].values()}
  assert {p['seed'] for p in plan}-used==set(q['remaining_seed_order'])
  for p in plan:
   assert (p['world_id'],p['split'])==(previous[p['seed']]['world_id'],previous[p['seed']]['split'])
   if p['seed'] in used:assert p==previous[p['seed']]
  assert l['reserved_macros']+sum(p['budget']['proposed_macro_decisions'] for p in plan if p['seed'] not in used)<=q['actual_limits']['teacher_macro_decisions']
  (H/'controller.py').write_bytes(candidate.read_bytes())
  (OUT/'collection_plan.jsonl').write_bytes((H/'restoration/collection_plan_candidate.jsonl').read_bytes())
  after=source_hashes();assert {k for k in before if before[k]!=after[k]}=={(H/'controller.py').relative_to(ROOT).as_posix(),(OUT/'collection_plan.jsonl').relative_to(ROOT).as_posix()}
  record=dict(revision=11,tested_candidate_commit=commit,scope='Only restored unexecuted worlds; source snapshots and all old attempts unchanged',before_source_hashes=before,after_source_hashes=after,applied_epoch=time.time(),tests='controller_revision11_validation.log')
  write_json(H/'controller_revision11_record.json',record)
  r.update(actual_limits=q['actual_limits'],remaining_seed_order=q['remaining_seed_order'],source_hashes=after,current_maintenance_revision=11,budget_restoration_reference='evidence/agent2/phase0_v2_supplement/restoration/owner_registration.json',capture_deadline_epoch=q['capture_deadline_epoch'])
  r.pop('delivery_deadline_epoch',None)
  write_json(H/'registration.json',r)
  l.setdefault('budget_history',[]).append(dict(before_limits=l['limits'],after_limits=q['actual_limits'],applied_epoch=time.time(),reference=r['budget_restoration_reference']))
  l.setdefault('revision_history',[]).append(record)
  l.update(limits=q['actual_limits'],source_hashes=after,registration_sha256=digest(H/'registration.json'))
  assert protected=={k:l[k] for k in protected};write_json(lp,l)
  v=read(H/'source_versions.json');v['teachers'].append(dict(name='revision11',commit=commit,path=rel,sha256=digest(candidate),git_blob_verified_locally=True,copied_to_capture_path=(H/'controller.py').relative_to(ROOT).as_posix()))
  v['restored_plan']=dict(commit=commit,candidate_path=(H/'restoration/collection_plan_candidate.jsonl').relative_to(ROOT).as_posix(),sha256=digest(OUT/'collection_plan.jsonl'),prior_plan_sha256=digest(H/'restoration/baseline/collection_plan.jsonl'))
  write_json(H/'source_versions.json',v)
  q.update(status='applied_at_closed_world_boundary',applied_epoch=time.time(),tested_candidate_commit=commit);write_json(H/'restoration/owner_registration.json',q)
  manifest=OUT/'package_manifest.json';assert manifest.read_bytes()==(H/'restoration/baseline/package_manifest.json').read_bytes()
  manifest.unlink() # Exact prior copy remains archived and in immutable published Git commits.
  print(json.dumps(dict(limits=l['limits'],resets_used=len(l['attempts']),macros_used=l['reserved_macros'],original_clock=l['started'],remaining_seconds=l['started']+28800-time.time(),revision11_commit=commit)))
if __name__=='__main__':main()
