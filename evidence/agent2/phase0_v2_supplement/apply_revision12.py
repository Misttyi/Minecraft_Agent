"""Activate tested craft completion only after017 and its batch have closed."""
import copy,json,subprocess,time
from .record import H,OUT,ROOT,digest
from .runtime import Lock,read,source_hashes
from .live_io import write_json

def main():
 if (H/'batch_collect.lock').exists():raise RuntimeError('batch still active')
 with Lock(H/'live_accounting/active.lock'):
  lp=H/'live_accounting/ledger.json';l=read(lp);r=read(H/'registration.json')
  assert len(l['attempts'])==17 and all(a.get('ended') is not None for a in l['attempts'].values())
  before=source_hashes();assert l['source_hashes']==r['source_hashes']==before
  protected=copy.deepcopy({k:l[k] for k in ('started','limits','reserved_macros','attempts')})
  candidate=H/'controller_revision12.py';rel=candidate.relative_to(ROOT).as_posix()
  commit=subprocess.check_output(['git','log','-1','--format=%H','--',rel],text=True).strip()
  assert subprocess.check_output(['git','show',commit+':'+rel])==candidate.read_bytes()
  fence=(OUT/'raw/018_720116').resolve()
  assert fence.parent==(OUT/'raw').resolve() and sorted(p.name for p in fence.iterdir())==['MAINTENANCE.json']
  assert read(fence/'MAINTENANCE.json')['no_reset_reserved']
  archive=H/'registration_before_controller_revision12.json';assert not archive.exists()
  archive.write_bytes((H/'registration.json').read_bytes())
  (H/'controller.py').write_bytes(candidate.read_bytes());after=source_hashes()
  assert {k for k in before if before[k]!=after[k]}=={(H/'controller.py').relative_to(ROOT).as_posix()}
  record=dict(revision=12,tested_candidate_commit=commit,before_source_hashes=before,after_source_hashes=after,applied_epoch=time.time(),reason='Real017 reached2000ticks with collected timber/table but incomplete tools. Allow finish-only preparation until3200ticks if wood was already collected and usable materials remain. Next training slot116 prioritizes the missing full chain over its secondary Sheep preference after017 failed. No old recording altered; no extra world or budget.',tests='controller_revision12_validation.log')
  write_json(H/'controller_revision12_record.json',record)
  r.update(source_hashes=after,current_maintenance_revision=12);write_json(H/'registration.json',r)
  l.setdefault('revision_history',[]).append(record);l.update(source_hashes=after,registration_sha256=digest(H/'registration.json'))
  assert protected=={k:l[k] for k in protected};write_json(lp,l)
  v=read(H/'source_versions.json');v['teachers'].append(dict(name='revision12',commit=commit,path=rel,sha256=digest(candidate),git_blob_verified_locally=True,copied_to_capture_path=(H/'controller.py').relative_to(ROOT).as_posix()));write_json(H/'source_versions.json',v)
  (fence/'MAINTENANCE.json').unlink();fence.rmdir()
  print(json.dumps(dict(revision=12,candidate_commit=commit,resets=len(l['attempts']),charged=l['reserved_macros'],original_clock=l['started'])))
if __name__=='__main__':main()
