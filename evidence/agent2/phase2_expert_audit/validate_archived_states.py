"""Stage4: existing real interventions + offline real-call-chain witness.
This module cannot start MineRL and does not produce new training labels.
"""
import importlib, json, sys, types, hashlib
from pathlib import Path
from .audit_history import H,D,write
from mc_rl.features import EpisodeMemory,snapshot
from mc_rl.tasks import TaskTracker,get_task
from evidence.agent2.phase0_v2_supplement.controller import SupplementTeacher

def run():
    package=types.ModuleType('mc_rl.phase2_dagger')
    package.__path__=[str(H/'inputs/e13a777/mc_rl/phase2_dagger')]
    sys.modules['mc_rl.phase2_dagger']=package
    Sidecar=importlib.import_module('mc_rl.phase2_dagger.teacher').TeacherSidecar
    raw=dict(location_stats=dict(xpos=0.,ypos=64.,zpos=0.,yaw=0.,pitch=0.),
        life_stats=dict(life=20.,food=20.,air=300.),inventory={},
        privileged=dict(logs=[],entities=[],ray=None))
    t=Sidecar(0);s0,p,a0,intent=t.query(raw,0,'noop')
    t.mem.ticks=8;t.settle_previous(raw,a0,8)
    s1,p,a1,intent=t.query(raw,8,a0)
    mem=EpisodeMemory();mem.observe(snapshot(raw,mem));mem.ticks=8;mem.observe(snapshot(raw,mem))
    assert s0['stuck']==s1['stuck']==t.mem.stuck==0 and mem.stuck==1
    sidecar=dict(kind='offline_actual_source_call_chain_fixture',teacher_stuck_at_tick8=s1['stuck'],
        public_memory_stuck_at_tick8=mem.stuck,first_action=a0,second_action=a1,
        owner='Agent3 sidecar, no changes made',
        evidence='teacher.py begin_boundary observes only when spawn is None; settle_previous calls TaskTracker.update but not EpisodeMemory.observe.',
        implication='Expert _go/stuck logic cannot be assumed active from student vec.stuck; teacher uses its own stale state.')
    rows=json.loads((H/'dagger27_checks.json').read_text());reviews=json.loads((H/'dagger27_reuse.json').read_text())
    validations=[]
    for r,review in zip(rows,reviews):
        validations.append(dict(row_id=r['row_id'],seed=r['seed'],tick=r['tick'],tick_after=r['tick_after'],
            pre_state_sha256=r['pre_sha256'],pov_shape=[64,64,3],vec_dim=67,mask_dim=33,condition='goal:gathering',
            student_action=r['student_action'],expert_action=r['action'],legal=r['mask_legal'],
            previously_executed_in_real_environment=True,new_execution=False,
            progress=dict(fixed_target_error_before=r['pre_yaw_error'],fixed_target_error_after=r['post_yaw_error'],
                distance_before=r['distance_before'],distance_after=r['distance_after'],
                confirmed=r['fixed_target_progress'],log_delta=r['log_delta']),
            public_evidence=review['visual_evidence'],result=review['verdict'],admit=False,
            limitation='Different student/expert actions do not alone prove the student action would fail; counterfactual outcome not recorded.'))
    write(H/'stage4_validation.json',dict(real_starts=0,full_capability_gate_passed=False,
        validations=validations,sidecar_memory_witness=sidecar,
        night=dict(seed=91031611,student_failure_confirmed=True,
            expert_corrective_action=None,reason='No expert executed on this archived state; full privilege/memory missing; no new authorization.'),
        stop_reason='No capability has both a verified student-visible corrective target and missing eligible data with authorized real budget.'))
    print(json.dumps(dict(existing_real_interventions_checked=len(validations),new_starts=0,sidecar_witness=sidecar)))
if __name__=='__main__':run()
