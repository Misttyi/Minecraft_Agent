"""Use remaining original wall budget for six unexecuted worlds, without extending it."""
import copy,json,time,subprocess
from .record import H,OUT,ROOT,digest
from .runtime import Lock,read,source_hashes,remaining
from .live_io import write_json

def main():
 if (H/'batch_collect.lock').exists():raise RuntimeError('batch active')
 with Lock(H/'live_accounting/active.lock'):
  lp=H/'live_accounting/ledger.json';l=read(lp);r=read(H/'registration.json');q=read(H/'restoration/wall_reallocation_proposal.json')
  assert len(l['attempts'])==18 and all(a.get('ended') is not None for a in l['attempts'].values())
  assert q['status']=='pending_closed018_feasibility_check'
  available=remaining(l);assert available>=q['remaining_plan_seconds']+q['reserve_finalization_seconds']
  before=source_hashes();assert l['source_hashes']==r['source_hashes']==before
  protected=copy.deepcopy({k:l[k] for k in ('started','limits','reserved_macros','attempts')})
  candidate=H/'restoration/collection_plan_wall_candidate.jsonl';rel=candidate.relative_to(ROOT).as_posix()
  commit=subprocess.check_output(['git','log','-1','--format=%H','--',rel],text=True).strip()
  assert subprocess.check_output(['git','show',commit+':'+rel])==candidate.read_bytes()
  old={p['seed']:p for p in [json.loads(s) for s in (OUT/'collection_plan.jsonl').read_text().splitlines()]};plan=[json.loads(s) for s in candidate.read_text().splitlines()]
  for p in plan:
   expected=copy.deepcopy(old[p['seed']])
   if p['seed'] in q['seeds']:expected['budget']['proposed_wall_seconds']=q['per_world_wall_seconds']
   assert p==expected
  used={a['seed'] for a in l['attempts'].values()};assert set(q['seeds'])==set(old)-used
  fence=(OUT/'raw/019_720114').resolve();assert fence.parent==(OUT/'raw').resolve() and sorted(p.name for p in fence.iterdir())==['MAINTENANCE.json'] and read(fence/'MAINTENANCE.json')['no_reset_reserved']
  for src,name in ((H/'registration.json','registration_before_wall_reallocation.json'),(OUT/'collection_plan.jsonl','collection_plan_before_wall_reallocation.jsonl'),(lp,'ledger_before_wall_reallocation.json')):
   dst=H/'restoration'/name;assert not dst.exists();dst.write_bytes(src.read_bytes())
  (OUT/'collection_plan.jsonl').write_bytes(candidate.read_bytes());after=source_hashes()
  assert {k for k in before if before[k]!=after[k]}=={(OUT/'collection_plan.jsonl').relative_to(ROOT).as_posix()}
  q.update(status='applied_at_closed018',applied_epoch=time.time(),available_wall_seconds_at_application=available,original_clock=l['started'],limits_unchanged=l['limits'],candidate_commit=commit)
  write_json(H/'restoration/wall_reallocation_proposal.json',q)
  r.update(source_hashes=after,plan_reallocation_reference='evidence/agent2/phase0_v2_supplement/restoration/wall_reallocation_proposal.json');write_json(H/'registration.json',r)
  l.setdefault('plan_history',[]).append(dict(reference=r['plan_reallocation_reference'],before_source_hashes=before,after_source_hashes=after,applied_epoch=q['applied_epoch']))
  l.update(source_hashes=after,registration_sha256=digest(H/'registration.json'));assert protected=={k:l[k] for k in protected};write_json(lp,l)
  v=read(H/'source_versions.json');v.setdefault('plan_revisions',[]).append(dict(commit=commit,path=rel,sha256=digest(candidate),scope='Only six unused per-world wall ceilings1200->1500; original cumulative wall clock/cap unchanged'));write_json(H/'source_versions.json',v)
  (fence/'MAINTENANCE.json').unlink();fence.rmdir()
  print(json.dumps(dict(remaining_wall_seconds=available,remaining_plan_seconds=9000,reserve_seconds=900,resets=len(l['attempts']),charged_macros=l['reserved_macros'])))
if __name__=='__main__':main()
