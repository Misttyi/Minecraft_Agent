"""Export one explicitly reviewed correction; preserve all other rows as diagnostics."""
import hashlib,json,shutil,subprocess
from pathlib import Path
import numpy as np
from .review import run as review,load
from mc_rl.macros import MACRO_INDEX
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def main():
    review();summaries=json.loads((H/'review.json').read_text());assert len(summaries)==2
    f=H/'real/02_91032003';r=load(f/'completed.jsonl')[0];a=np.load(f/'pre_000000.npz',allow_pickle=False)
    assert r['student_action']=='chop' and r['priv']['ray'] is None
    assert r['action']=='turn_right' and r['vector_provenance']=='actual_frozen_policy_input'
    effect=summaries[1]['candidate_corrections'][0];assert effect['yaw_error_before']-effect['yaw_error_after']>10
    assert a['mask'][MACRO_INDEX[r['action']]]
    vocab=json.loads((H.with_name('phase2_expert_repair')/'runtime_snapshot/runs/bc/phase1_1_bc/condition_map.json').read_text())
    cid=vocab['conditions'][r['condition']]['id'];d=H/'targeted_data';d.mkdir(exist_ok=True)
    shutil.copyfile(f/'pre_000000.npz',d/'accepted_pre.npz')
    np.savez_compressed(d/'corrections.npz',pov=a['pov'][None],vec=a['vec'][None],mask=a['mask'][None],
        action=np.array([MACRO_INDEX[r['action']]],np.int64),condition_id=np.array([cid],np.int64),
        student_action=np.array([MACRO_INDEX[r['student_action']]],np.int64))
    row=dict(id='agent2_followup_02_91032003_0',world='agent2_followup_02_91032003',seed=91032003,tick=0,index=0,
        split='train_candidate_pending_agent3_acceptance',status='eligible_agent2_reviewed',
        condition=r['condition'],condition_id=cid,action=r['action'],action_index=MACRO_INDEX[r['action']],
        original_student_action=r['student_action'],pre_sha256=r['pre_sha256'],
        pre_file_sha256=sha(d/'accepted_pre.npz'),source='real/02_91032003',
        source_registration_sha256=sha(f/'registration.json'),pixel_evidence=r['candidate']['pixel_evidence'],
        visual_review='Agent 2 inspected original 64x64 POV and calibrated ROI: brown trunk right of centre is visible under canopy; after right turn it centres and ray hits log. Original unmodified arrays retained.',
        failure_case='Stationary student chop has no ray hit; unlike hit=block/type=air plants, this is empty-space chopping.',
        public_input='Actual frozen CBC1.1 POV, 67-vector, effective 33-mask and original goal:gathering; no hidden fields in exported model input.',
        expert_public_basis='Visible brown trunk to the right of the view centre; existing privileged geometry only proposes and verifies the reviewed target.',
        correction='turn_right (15 degrees)',
        progress=dict(yaw_error_before=effect['yaw_error_before'],yaw_error_after=effect['yaw_error_after'],
            macro_ticks=8,subsequent_chain_log_gain=1,full_chain_ticks=136,life_before=20,life_after=20),
        acceptance='Actual student input + genuine no-hit prestate + visible target + legal mask + same-target angle improvement all passed.',
        attempt_cap='This follow-up at most 2 starts,1200 macros,1800 seconds,one instance; no further starts.',
        stop='One verified correction and one typed-drop locomotion-to-inventory chain obtained; stop without collecting duplicates.',
        limitation='Only this first row is student correction. Subsequent pickup actions use typed geometry and are diagnostic teacher continuation, not training labels.')
    write(d/'manifest.json',dict(schema='agent2.phase2.targeted.v2',count=1,eligible_rows=[row],
        dataset_file='corrections.npz',dataset_sha256=sha(d/'corrections.npz'),training_updates=0,
        world_isolation='Seed91032003 was a DAgger collection world, not a held-out evaluation world; this package must never be counted as independent validation.',
        excluded=[dict(id='01_91032003:0',reason='Physical chain succeeded but ray hit block with encoded air: plant clearing can be a valid chop, so student failure is ambiguous.'),
            dict(id='remaining_8_expert_macros',reason='Teacher continuation after takeover, not actual student failure prestates.')]))
    ledger=json.loads((H/'ledger.json').read_text());assert ledger['starts']==2 and ledger['macros']==10
    for attempt in ledger['attempts']:
        f=ROOT/attempt['folder'];reg=json.loads((f/'registration.json').read_text(encoding='utf8'))
        for name,digest in reg['source_hashes'].items():assert sha(f/'source_snapshot'/name)==digest
    write(H/'budget_closeout.json',dict(new_starts=2,new_macros=10,new_ticks=240,
        real_runtime_seconds=sum(a['ended']-a['started'] for a in ledger['attempts']),
        previous_starts=3,previous_macros=215,previous_ticks=3320,
        phase2_total_starts=5,phase2_total_macros=225,phase2_total_ticks=3560,
        concurrency=1,training_updates=0,eligible_new_corrections=1,ordinary_demo_campaigns=0,
        both_runs_log_gain=1,typed_drop_movement_verified_run='02_91032003'))
    # Preserve both prior published packages byte-for-byte, using one git batch.
    oldpaths=subprocess.check_output(['git','ls-tree','-r','--name-only','7bfe0b7','--',
        'evidence/agent2/phase2_expert_audit','evidence/agent2/phase2_expert_repair'],cwd=ROOT).decode().splitlines()
    blobs=subprocess.check_output(['git','cat-file','--batch'],cwd=ROOT,input=('\n'.join('7bfe0b7:'+p for p in oldpaths)+'\n').encode());pos=0
    for name in oldpaths:
        end=blobs.index(b'\n',pos);size=int(blobs[pos:end].split()[2]);blob=blobs[end+1:end+1+size];pos=end+size+2
        assert (ROOT/name).read_bytes()==blob,name
    for name in ['evidence/agent2/phase0_v2_supplement/controller.py','mc_rl/privileged.py']:
        assert (ROOT/name).read_bytes()==subprocess.check_output(['git','show','1f39de9:'+name],cwd=ROOT)
    write(H/'verification.json',dict(status='passed',new_macro_rows_aligned=10,old_published_files_unchanged=len(oldpaths),
        runtime_source_snapshots_verified=True,original_expert_files_unchanged=True,
        tests=7,eligible_agent2_rows=1,teacher_continuations=8,ambiguous_failure_rows_excluded=1,
        physical_pickup='typed log -> forward -> one-step jump -> heading adjustment -> forward -> inventory +1',
        expert_pickup_learning_labels=0,reason='Those actions followed expert takeover; not student failure prestates.'))
    files=[]
    for p in sorted(H.rglob('*')):
        if p.is_file() and p.name not in ('delivery_manifest.json','active.lock') and '__pycache__' not in p.parts:
            files.append(dict(path=p.relative_to(H).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    canonical=''.join(r['path']+'\t'+str(r['bytes'])+'\t'+r['sha256']+'\n' for r in files)
    digest=hashlib.sha256(canonical.encode()).hexdigest()
    write(H/'delivery_manifest.json',dict(algorithm='sha256 of UTF-8 path<TAB>bytes<TAB>sha256<LF>, path-sorted',payload_sha256=digest,
        files=files,file_count=len(files),payload_bytes=sum(r['bytes'] for r in files),excludes=['delivery_manifest.json','active.lock','__pycache__','external handoff']))
    print(json.dumps(dict(package_sha256=digest,dataset_sha256=sha(d/'corrections.npz'),eligible=1,files=len(files))))
if __name__=='__main__':main()
