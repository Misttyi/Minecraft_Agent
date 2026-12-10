"""Apply the owner's lower caps only with all workers and the batch closed."""
import copy,json,time
from .record import H,OUT,digest
from .runtime import Lock,read,source_hashes,limits_ok
from .live_io import write_json

def main():
 if (H/'batch_collect.lock').exists():raise RuntimeError('batch still running')
 request=read(H/'user_budget_reduction.json');limits_ok(request['actual_limits'])
 with Lock(H/'live_accounting/active.lock'):
  lp=H/'live_accounting/ledger.json';l=read(lp);r=read(H/'registration.json')
  if any(a.get('ended') is None for a in l['attempts'].values()):raise RuntimeError('unfinished attempt')
  assert l['started']==request['original_clock']
  assert len(l['attempts'])<=request['actual_limits']['reset_attempts'] and l['reserved_macros']<=request['actual_limits']['teacher_macro_decisions']
  assert l['source_hashes']==r['source_hashes']==source_hashes()
  fences=[]
  for name in ('013_720112','015_720114'):
   f=(OUT/'raw'/name).resolve()
   if f.parent!=(OUT/'raw').resolve() or sorted(p.name for p in f.iterdir())!=['MAINTENANCE.json']:raise RuntimeError('unexpected fence contents')
   assert read(f/'MAINTENANCE.json')['no_reset_reserved']
   fences.append(f)
  if time.time()>=request['capture_deadline_epoch']:raise RuntimeError('capture deadline already reached; finalize only')
  protected=copy.deepcopy({k:l[k] for k in ('started','attempts','reserved_macros','source_hashes')})
  archive=H/'registration_before_user_budget_reduction.json'
  if archive.exists():raise RuntimeError('already applied; inspect before retry')
  archive.write_bytes((H/'registration.json').read_bytes())
  (H/'ledger_before_user_budget_reduction.json').write_bytes(lp.read_bytes())
  r.update(actual_limits=request['actual_limits'],budget_reduction_reference='evidence/agent2/phase0_v2_supplement/user_budget_reduction.json',
   remaining_seed_order=request['remaining_seed_order'],capture_deadline_epoch=request['capture_deadline_epoch'],delivery_deadline_epoch=request['delivery_deadline_epoch'])
  write_json(H/'registration.json',r)
  l.setdefault('budget_history',[]).append(dict(before_limits=l['limits'],after_limits=request['actual_limits'],applied_epoch=time.time(),reference=r['budget_reduction_reference']))
  l.update(limits=request['actual_limits'],registration_sha256=digest(H/'registration.json'))
  assert protected=={k:l[k] for k in protected}
  write_json(lp,l)
  request.update(status='applied_at_closed_world_boundary',applied_epoch=time.time());write_json(H/'user_budget_reduction.json',request)
  # Remove only our uncharged, checked single-file maintenance markers.
  for f in fences:
   (f/'MAINTENANCE.json').unlink();f.rmdir()
  print(json.dumps(dict(limits=l['limits'],resets=len(l['attempts']),macros=l['reserved_macros'],clock_preserved=l['started'])))
if __name__=='__main__':main()
