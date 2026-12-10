"""One-time offline recovery of finalization interrupted after the real worker exited."""
import json,time,subprocess
from .record import H,OUT,ROOT,digest
from .runtime import Lock,read,source_hashes
from .live_io import finalize,write_json,append

def main():
    if (H/'batch_collect.lock').exists() or (H/'live_accounting/active.lock').exists():raise RuntimeError('live lock')
    check=subprocess.check_output(['wsl','-d','Ubuntu-24.04','--','/home/weixi/.local/share/mc-lwy/py38/bin/python','-B','-c',
        "from pathlib import Path; assert not any((p/'comm').exists() and (p/'comm').read_text().strip()=='java' for p in Path('/proc').glob('[0-9]*'));print('NO_JAVA')"],text=True)
    if 'NO_JAVA' not in check:raise RuntimeError('environment closure not checked')
    with Lock(H/'live_accounting/active.lock'):
        path=H/'live_accounting/ledger.json';ledger=read(path);a=ledger['attempts']['007_720106'];folder=ROOT/a['folder']
        if a.get('ended') is not None or (folder/'recording_manifest.json').exists():raise RuntimeError('already finalized')
        result=read(folder/'worker_result.json')
        if result!={'error':None,'status':'episode_end'}:raise RuntimeError('unexpected worker outcome')
        if ledger['source_hashes']!=source_hashes():raise RuntimeError('sources changed')
        original_hashes={p.relative_to(folder).as_posix():digest(p) for sub in ('boundaries','substeps') for p in (folder/sub).glob('*') if p.is_file()}
        audit=dict(reason='SIGINT intended to close a bounded failed search arrived after natural death during offline finalize. Worker already returned episode_end; no Java process remained. Rebuild exports from immutable durable boundary journals only.',
            episode_id='007_720106',worker_result=result,original_sha256=original_hashes,started=time.time(),
            real_resets_added=0,macro_decisions_added=0,source_hashes=ledger['source_hashes'])
        write_json(H/'attempt007_finalization_recovery.json',audit)
        metadata=dict(seed=a['seed'],world_id=a['world_id'],task=a['task'],split=a['split'],kind=a['kind'],action_repeat=8,
            official_commit='3add573f62ec1aad576012ef38c02cc73bac0edb',teacher='SupplementTeacher',source_hashes=ledger['source_hashes'],
            recording_stop='episode_end',error=None,finalization_recovery_audit='evidence/agent2/phase0_v2_supplement/attempt007_finalization_recovery.json')
        n,pending=finalize(folder,metadata)
        assert all(digest(folder/p)==sha for p,sha in original_hashes.items())
        trace=read(folder/'trace.json')['trace']
        a.update(observed_ticks=trace[-1]['ticks'],ended=time.time(),status='episode_end',error=None,
            completed_macros=n,pending_dispatch=pending,worker_exit=None,worker_exit_note='worker reported episode_end; supervisor exit interrupted during finalize; OS return code not persisted',
            finalization_recovered=True)
        write_json(path,ledger);append(H/'attempts.jsonl',a)
        write_json(H/'budget.json',dict(real_reset_attempts=len(ledger['attempts']),teacher_macro_decisions=ledger['reserved_macros'],
            real_ticks=sum(x.get('observed_ticks',0) for x in ledger['attempts'].values()),collection_wall_seconds=time.time()-ledger['started'],
            student_decisions=0,parameter_updates=0,paid_spend=0,actual_limits=ledger['limits'],stop_reason=a['status'],authoritative_ledger=str(path)))
        audit.update(ended=time.time(),completed_macros=n,pending_dispatch=pending,all_original_hashes_preserved=True)
        write_json(H/'attempt007_finalization_recovery.json',audit);print(json.dumps(a))
if __name__=='__main__':main()
