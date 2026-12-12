"""Package closed experiments and explicitly reviewed rows; never auto-admit labels."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np
from .review import run as review,load
from mc_rl.macros import MACRO_INDEX
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def main():
    review()
    ledger=json.loads((H/'ledger.json').read_text())
    assert all(a['status'] in ('closed','error') for a in ledger['attempts'])
    decisions=json.loads((H/'admission_review.json').read_text(encoding='utf8'))
    reg=json.loads((H/'registration.json').read_text(encoding='utf8'))
    assert ledger['starts']<=reg['limits']['starts'] and ledger['macros']<=reg['limits']['macros']
    frozen=H.with_name('phase2_expert_repair')
    dependencies=json.loads((frozen/'runtime_inputs.json').read_text())
    for x in dependencies:assert sha(frozen/'runtime_snapshot'/x['path'])==x['sha256']
    for attempt in ledger['attempts']:
        f=ROOT/attempt['folder'];r=json.loads((f/'registration.json').read_text(encoding='utf8'))
        for n,digest in r['source_hashes'].items():assert sha(f/'source_snapshot'/n)==digest,(f,n)
    vocab=json.loads((frozen/'runtime_snapshot/runs/bc/phase1_1_bc/condition_map.json').read_text())
    target=H/'targeted_data';target.mkdir(exist_ok=True)
    accepted=[];arrays=[]
    for d in decisions['rows']:
        if d['status']!='eligible_agent2_reviewed':continue
        f=H/'real'/d['folder'];rows=load(f/'completed.jsonl.gz');r=rows[d['index']]
        receipt=json.loads((f/'receipt.json').read_text())
        assert receipt['mode']=='pickup' and receipt['seed']!=91031611
        assert r['failure'] and r['actual_policy_input'] and r['query']['roi']
        assert not r.get('interrupted') and r['tick_after']>r['tick_before']
        assert r['student_action']!=r['action'] and r['condition']=='goal:gathering'
        assert not any(x['source']=='expert' for x in rows[:d['index']])
        assert sum(x['log_delta'] for x in rows[d['index']:] if x['source']=='expert')>0
        with np.load(f/'pre.npz') as z:a={k:z[k][d['index']] for k in ('pov','vec','mask')}
        assert a['mask'][MACRO_INDEX[r['action']]]
        assert sha(f/'registration.json')==d['source_registration_sha256']
        cid=vocab['conditions'][r['condition']]['id']
        accepted.append(dict(d,condition=r['condition'],condition_id=cid,action=r['action'],
            action_index=MACRO_INDEX[r['action']],original_student_action=r['student_action'],
            tick=r['tick_before'],seed=receipt['seed'],pre_sha256=r['pre_sha256']))
        arrays.append((a,cid,MACRO_INDEX[r['action']],MACRO_INDEX[r['student_action']]))
    dataset=None
    if arrays:
        np.savez_compressed(target/'corrections.npz',pov=np.stack([a[0]['pov'] for a in arrays]),
            vec=np.stack([a[0]['vec'] for a in arrays]),mask=np.stack([a[0]['mask'] for a in arrays]),
            condition_id=np.array([a[1] for a in arrays],np.int64),action=np.array([a[2] for a in arrays],np.int64),
            student_action=np.array([a[3] for a in arrays],np.int64))
        dataset=dict(file='corrections.npz',sha256=sha(target/'corrections.npz'))
    else:assert not (target/'corrections.npz').exists(),'Do not leave a stale dataset'
    write(target/'manifest.json',dict(schema='agent2.phase2.pickup-retreat.v1',count=len(accepted),
        eligible_rows=accepted,dataset=dataset,decisions=decisions,training_updates=0,
        prior_approved_tree_correction=dict(commit='b438fbd0077d2a8c7dd83fc338d66dd9c19bb9aa',count=1,
            path='../phase2_expert_followup/targeted_data/corrections.npz',
            sha256='d5e46e2a1435944233d0dcbc0e5c4be602e3ba191bd31fbf66656fbe1564e33e'),
        isolation='91032003 collection-only;91031611 held-out historical evaluation, all its rows validation-only.',
        continuation='Every expert continuation after the first intervention is diagnostic, never a student correction.'))
    previous='b438fbd0077d2a8c7dd83fc338d66dd9c19bb9aa'
    prefixes=['evidence/agent2/phase2_expert_audit','evidence/agent2/phase2_expert_repair','evidence/agent2/phase2_expert_followup']
    paths=subprocess.check_output(['git','ls-tree','-r','--name-only',previous,'--']+prefixes,cwd=ROOT).decode().splitlines()
    blobs=subprocess.check_output(['git','cat-file','--batch'],cwd=ROOT,input=('\n'.join(previous+':'+p for p in paths)+'\n').encode());pos=0
    for p in paths:
        end=blobs.index(b'\n',pos);size=int(blobs[pos:end].split()[2]);blob=blobs[end+1:end+1+size];pos=end+size+2
        assert (ROOT/p).read_bytes()==blob,p
    for p in ['evidence/agent2/phase0_v2_supplement/controller.py','mc_rl/privileged.py']:
        assert (ROOT/p).read_bytes()==subprocess.check_output(['git','show','1f39de9:'+p],cwd=ROOT)
    ticks=sum(a['ticks'] for a in ledger['attempts']);elapsed=max(a['ended'] for a in ledger['attempts'])-ledger['started']
    reviews=json.loads((H/'review.json').read_text())
    executed=sum(r.get('executed_macro_rows',0) for r in reviews)
    write(H/'budget_closeout.json',dict(new_starts=ledger['starts'],new_macros=ledger['macros'],new_ticks=ticks,
        real_runtime_seconds=sum(a['ended']-a['started'] for a in ledger['attempts']),batch_elapsed_seconds=elapsed,
        registered_limits=reg['limits'],within_limits=elapsed<=reg['limits']['wall_seconds'],
        prior_starts=5,prior_macros=225,prior_ticks=3560,
        phase2_total_starts=5+ledger['starts'],phase2_total_macros=225+ledger['macros'],phase2_total_ticks=3560+ticks,
        new_executed_macro_rows=executed,new_reserved_but_unexecuted_rows=ledger['macros']-executed,
        concurrency=1,training_updates=0,new_eligible_pickup_rows=len(accepted),prior_eligible_tree_rows=1,
        project_balance='Not claimed: user explicitly waived remaining-balance gate; cumulative Phase2 spending retained.'))
    write(H/'verification.json',dict(status='passed',aligned_real_macro_rows=ledger['macros'],
        old_published_files_unchanged=len(paths),frozen_dependencies_verified=len(dependencies),
        all_run_source_snapshots_verified=True,original_expert_and_privileged_unchanged=True,
        automatic_roi_is_not_semantic_proof=True,admission_requires_explicit_pixel_and_effect_review=True))
    files=[dict(path=p.relative_to(H).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(H.rglob('*'))
        if p.is_file() and p.name not in ('delivery_manifest.json','active.lock') and '__pycache__' not in p.parts]
    canonical=''.join(x['path']+'\t'+str(x['bytes'])+'\t'+x['sha256']+'\n' for x in files)
    digest=hashlib.sha256(canonical.encode()).hexdigest()
    write(H/'delivery_manifest.json',dict(algorithm='sha256 of UTF-8 path<TAB>bytes<TAB>sha256<LF>, path-sorted',
        payload_sha256=digest,files=files,file_count=len(files),payload_bytes=sum(x['bytes'] for x in files),
        excludes=['delivery_manifest.json','active.lock','__pycache__','external handoff']))
    print(json.dumps(dict(package_sha256=digest,dataset=dataset,eligible=len(accepted),files=len(files))))
if __name__=='__main__':main()
