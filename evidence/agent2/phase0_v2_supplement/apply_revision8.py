"""Apply tested recorder-only recovery repair between worlds; never starts Minecraft."""
import copy,json,time,subprocess
from .record import H,OUT,ROOT,digest
from .runtime import Lock,read,source_hashes
from .live_io import write_json

def main():
    if (H/'batch_collect.lock').exists():raise RuntimeError('batch must finish at maintenance fence first')
    ledger_path=H/'live_accounting/ledger.json'
    with Lock(H/'live_accounting/active.lock'):
        ledger=read(ledger_path);registration=read(H/'registration.json')
        if any(a.get('ended') is None for a in ledger['attempts'].values()):raise RuntimeError('unfinished attempt')
        before=source_hashes()
        if registration['source_hashes']!=before or ledger['source_hashes']!=before:raise RuntimeError('source binding mismatch')
        protected=copy.deepcopy({k:ledger[k] for k in ('started','reserved_macros','limits','attempts')})
        candidate_path=(H/'controller_revision8.py').relative_to(ROOT).as_posix()
        candidate_commit=subprocess.check_output(['git','log','-1','--format=%H','--',candidate_path],cwd=str(ROOT),text=True).strip()
        if not candidate_commit or subprocess.check_output(['git','show',candidate_commit+':'+candidate_path],cwd=str(ROOT))!=(H/'controller_revision8.py').read_bytes():raise RuntimeError('candidate must match committed tested source')
        archive=H/'registration_before_controller_revision8.json'
        if archive.exists():raise RuntimeError('revision already attempted; inspect before retry')
        fence=(OUT/'raw/009_720108').resolve()
        if fence.parent!=(OUT/'raw').resolve() or sorted(p.name for p in fence.iterdir())!=['MAINTENANCE.json']:
            raise RuntimeError('unexpected maintenance fence contents')
        if not read(fence/'MAINTENANCE.json')['no_reset_reserved']:raise RuntimeError('fence accounting')
        if any(a['seed']==720108 for a in ledger['attempts'].values()):raise RuntimeError('ninth world already charged')
        archive.write_bytes((H/'registration.json').read_bytes())
        (H/'controller.py').write_bytes((H/'controller_revision8.py').read_bytes())
        after=source_hashes();changed=[k for k in before if before[k]!=after[k]]
        if changed!=[(H/'controller.py').relative_to(ROOT).as_posix()]:raise RuntimeError('unexpected source changes')
        record=dict(date='2026-12-10',maintained_by='agent2',owner_entrypoint_confirmation_unchanged=True,
            scope='recording controller only; registered runtime, official code, plan, limits and first clock unchanged',
            reason='Real008 XPOrb normalized to generic mob falsely preempted pickup despite no named hostile. Generic mob is not hostile proof; retain named-hostile retreat. Prepared cook allowance2400ticks, unprepared1200, food<=5 preempts. R7 isolated XP fix stayed diagnostic-only. Official code/budgets/plan unchanged.',
            tested_candidate_commit=candidate_commit,
            tests=['controller_revision8_validation.log','revision8_mock/recording_manifest.json'],
            before=dict(source_hashes=before,registration_sha256=digest(archive),started=ledger['started'],
                        reset_attempts=len(ledger['attempts']),reserved_macros=ledger['reserved_macros']),
            after_source_hashes=after)
        write_json(H/'controller_revision8_record.json',record)
        registration.update(source_hashes=after,current_maintenance_revision=8)
        write_json(H/'registration.json',registration)
        ledger.setdefault('revision_history',[]).append(record)
        ledger.update(source_hashes=after,registration_sha256=digest(H/'registration.json'))
        assert protected=={k:ledger[k] for k in protected}
        write_json(ledger_path,ledger)
        versions=read(H/'source_versions.json')
        versions['teachers'].append(dict(name='revision8',commit=candidate_commit,path=candidate_path,sha256=after[(H/'controller.py').relative_to(ROOT).as_posix()],git_blob_verified_locally=True,copied_to_capture_path=(H/'controller.py').relative_to(ROOT).as_posix()))
        write_json(H/'source_versions.json',versions)
        # Only remove this known, uncharged single marker and its now-empty directory.
        (fence/'MAINTENANCE.json').unlink();fence.rmdir()
        print(json.dumps(dict(revision=8,resets=len(ledger['attempts']),macros=ledger['reserved_macros'],
            original_clock=ledger['started'],elapsed_seconds=time.time()-ledger['started'])))
if __name__=='__main__':main()
