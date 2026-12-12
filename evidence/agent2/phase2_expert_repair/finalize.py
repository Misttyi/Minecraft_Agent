"""Offline closeout only: verify originals, isolate candidates, hash delivery."""
import hashlib,json,math,subprocess
from pathlib import Path
import numpy as np
from .review_runs import run as review,load
from evidence.agent2.phase0_v2_supplement.controller import target_angles,wrap
from mc_rl.macros import MACRO_INDEX
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

def main():
    review()
    ledger=json.loads((H/'ledger.json').read_text(encoding='utf8'));assert ledger['starts']==3
    assert all(a['status']=='closed' for a in ledger['attempts'])
    assert ledger['macros']==sum(a['macros'] for a in ledger['attempts'])==215
    manifests=[];candidates=[];continuations=[]
    notes={
      '01_91032003':dict(visual='近处白色树干可见，转向/砍树前后帧可核；首条候选指定的较远原木无法与画面中同类树干唯一对应。',
        decision='hold',reason='首条介入未直接保存实际模型vec，目标身份未完成逐像素匹配；几何进展不替代输入与可见性验收。'),
      '02_91031611':dict(visual='白天林地、水面及远处树干可见；本局并非夜间失败复现。',
        decision='hold',reason='首条介入未直接保存实际模型vec，且当前帧中具体被选树干未可靠匹配；不放行。'),
      '03_91032003':dict(visual='左近处白色树干、左前远处白色树干及右边棕色树干可见；不能在64×64原像素中可靠确认所选[-2,1.5,6]原木。',
        decision='exclude_training',reason='实际学生输入已保存且角度进展成立，但几何候选目标缺少明确的公开像素对应；可学习性门槛未通过。')}
    for a in ledger['attempts']:
        f=ROOT/a['folder'];rows=load(f/'completed.jsonl');reg=json.loads((f/'registration.json').read_text(encoding='utf8'))
        for name,digest in reg['source_hashes'].items():
            assert sha(f/'source_snapshot'/name)==digest,(f,name)
        for r in rows:
            if r['source']!='expert':continue
            ident=f.name+':'+str(r['index'])
            if not r['failure_predicate']:
                continuations.append(dict(id=ident,decision='diagnostic_teacher_continuation_not_student_failure',
                    source=f.relative_to(ROOT).as_posix(),index=r['index']));continue
            before=r['state_before'];after=r['state_after'];point=r['candidate']['target']
            after_point=[before[k]+v-after[k] for k,v in zip(('x','y','z'),point)]
            eb=abs(wrap(target_angles(*point)[0]-before['yaw']));ea=abs(wrap(target_angles(*after_point)[0]-after['yaw']))
            p=f/('pre_%06d.npz'%r['index']);arr=np.load(p,allow_pickle=False)
            assert arr['mask'][MACRO_INDEX[r['action']]]
            item=dict(id=ident,seed=a['seed'],index=r['index'],tick_before=r['tick_before'],tick_after=r['tick_after'],
                original_student_action=r['student_action'],expert_action=r['action'],condition=r['condition'],
                failure_predicate=r['failure_predicate'],target=point,angle_error_before=eb,angle_error_after=ea,
                fixed_world_target_angular_progress=eb-ea,log_delta=r['log_delta'],
                pre_file=p.relative_to(ROOT).as_posix(),pre_file_sha256=sha(p),pre_sha256=r['pre_sha256'],
                vector_provenance=r.get('vector_provenance','independent_memory_projection_at_first_intervention'),
                mask_legal=True,review_image='review/'+f.name+'_0.png',**notes[f.name])
            candidates.append(item)
        manifests.append(dict(folder=f.name,source_snapshot_sha_verified=True,macros=a['macros'],ticks=a['ticks'],
            expert_executed_macros=a['corrections'],stop=a['stop'],log_gain=a['final']['log'],
            runtime_seconds=a['ended']-a['started']))
    assert len(candidates)==3 and len(continuations)==7
    write(H/'manual_review.json',dict(method='Manual review of original 64x64 RGB, nearest-neighbour enlargement; no generated or enhanced scene.',
        candidates=candidates,teacher_continuations=continuations,training_eligible=0,reviewer='Agent 2'))
    automated=json.loads((H/'real_verification.json').read_text(encoding='utf8'))
    for run in automated:
        run['visual_review']='completed; see manual_review.json; no eligible training correction'
    write(H/'real_verification.json',automated)
    data=H/'targeted_data';data.mkdir(exist_ok=True)
    # Empty by decision, not lost output. Never export held rows with positive labels.
    write(data/'manifest.json',dict(schema='agent2.phase2.targeted.v1',status='stopped_quality_gate',
        eligible_rows=[],count=0,diagnostic_candidate_manifest='../manual_review.json',
        source_validation_runs=manifests,reason='No candidate passed all actual-input, public-target and real-effect gates.',
        training_updates=0,conditions_modified=False,heldout_worlds_promoted_to_training=False))
    write(H/'budget_closeout.json',dict(user_override='Project remaining balance not used as a gate per latest user instruction.',
        ledger='ledger.json',new_real_starts=ledger['starts'],new_real_macros=ledger['macros'],
        new_real_ticks=sum(a['ticks'] for a in ledger['attempts']),
        real_runtime_seconds=sum(a['ended']-a['started'] for a in ledger['attempts']),
        cumulative_batch_elapsed_until_last_close=max(a['ended'] for a in ledger['attempts'])-ledger['started'],
        registered_limits=json.loads((H/'registration.json').read_text(encoding='utf8'))['batch_limits'],
        instances=1,training_updates=0,ordinary_demo_collection=0,eligible_new_corrections=0))
    frozen=json.loads((H/'runtime_inputs.json').read_text(encoding='utf8'))
    for r in frozen:
        p=H/'runtime_snapshot'/r['path'];assert sha(p)==r['sha256']
        original=subprocess.check_output(['git','show','e13a777:'+r['path']],cwd=ROOT)
        assert p.read_bytes()==original
    for name in ['evidence/agent2/phase0_v2_supplement/controller.py','mc_rl/privileged.py']:
        assert (ROOT/name).read_bytes()==subprocess.check_output(['git','show','1f39de9:'+name],cwd=ROOT)
    # Old package verifier's schema is retained; byte equality against published
    # audit commit covers its whole directory without regenerating any evidence.
    tracked=subprocess.check_output(['git','ls-tree','-r','--name-only','a73a359','--','evidence/agent2/phase2_expert_audit'],cwd=ROOT).decode().splitlines()
    for name in tracked:assert (ROOT/name).read_bytes()==subprocess.check_output(['git','show','a73a359:'+name],cwd=ROOT)
    write(H/'verification.json',dict(status='passed',closed_runs=manifests,
        macro_pre_post_and_mask_alignment='all 215 rows passed; not equivalent to training eligibility',
        actual_student_input_directly_captured_candidates=['03_91032003:0'],
        frozen_runtime_files=len(frozen),original_audit_files_unchanged=len(tracked),
        original_controller_and_privileged_unchanged=True,eligible_training_rows=0))
    files=[]
    for p in sorted(H.rglob('*')):
        if p.is_file() and p.name not in ('delivery_manifest.json','active.lock') and '__pycache__' not in p.parts:
            files.append(dict(path=p.relative_to(H).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    canonical=''.join(r['path']+'\t'+str(r['bytes'])+'\t'+r['sha256']+'\n' for r in files)
    digest=hashlib.sha256(canonical.encode()).hexdigest()
    write(H/'delivery_manifest.json',dict(algorithm='sha256 of UTF-8 concatenation path<TAB>bytes<TAB>sha256<LF>, path sorted',
        excludes=['delivery_manifest.json','active.lock','__pycache__','external handoff receipt'],
        payload_sha256=digest,files=files,file_count=len(files),payload_bytes=sum(r['bytes'] for r in files)))
    print(json.dumps(dict(payload_sha256=digest,files=len(files),eligible=0,new_starts=3,new_macros=215)))
if __name__=='__main__':main()
