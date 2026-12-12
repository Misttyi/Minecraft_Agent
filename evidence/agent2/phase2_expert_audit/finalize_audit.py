"""Verify frozen inputs, budget evidence and audit outputs; no runtime starts."""
import hashlib,json,sqlite3,subprocess
from collections import Counter
from .audit_history import H,D,read,write

ROOT=H.parents[2]
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT)
def sha(b):return hashlib.sha256(b).hexdigest()
def run():
    manifest=json.loads((H/'input_manifest.json').read_text())
    for r in manifest['files']:
        b=(H/r['snapshot']).read_bytes()
        assert len(b)==r['bytes'] and sha(b)==r['sha256'],r['snapshot']
        assert b==git('cat-file','blob',r['blob']),r['snapshot']
    assert (H/'inputs/1f39de9/evidence/agent2/phase0_v2_supplement/controller.py').read_bytes()==(H/'inputs/e13a777/mc_rl/phase2_dagger/teacher_controller.py').read_bytes()
    for p in ['evidence/agent2/phase0_v2_supplement/controller.py','mc_rl/privileged.py']:
        # Git working trees may have CRLF, compare Git-normalized logical source too.
        assert (ROOT/p).read_text(encoding='utf8')==git('show','1f39de9:'+p).decode().replace('\r\n','\n')
    locks=json.loads((H/'inputs/e13a777/runs/bc/phase2_dagger/locks/inputs.json').read_text())
    wsha=sha(git('show','e13a777:'+locks['weights']));assert wsha==locks['weights_sha256']
    teacher_sha=sha(git('show','e13a777:'+locks['teacher_file']));assert teacher_sha==locks['teacher_sha256']
    # Read-only SQLite: never mutate the original budget or copied evidence.
    p=H/'inputs/e13a777/runs/bc/phase2_dagger/budget.sqlite'
    db=sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    launches=[dict(r) for r in db.execute('select * from launches order by id')]
    decisions=db.execute('select count(*) from decisions').fetchone()[0];db.close()
    pairs=[json.loads(p.read_text()) for p in sorted((D/'eval/minerl').glob('pair_*.json'))]
    budget=dict(project_cumulative_remaining_verified=False,new_real_authorization=False,
        authorized_new_starts=0,actual_new_starts=0,actual_new_macros=0,student_updates=0,
        phase0_previous_starts=24,phase0_previous_cap=24,phase0_previous_charged_macros=25825,
        phase0_previous_elapsed_seconds=26021.7322537899,
        dagger_sqlite_launches=launches,dagger_sqlite_decision_rows=decisions,
        dagger_summary=json.loads((D.parent/'budget_summary.json').read_text()),
        archived_evaluation_pairs=pairs,
        discrepancies=['DAgger collection launch count6 vs lock max_starts4; two failed/void starts are charged.',
          'Four paired evaluations are archived but DAgger budget summary/SQLite has no evaluation launches.',
          'Historical DAgger global_remaining is not a verified project-wide balance including Phase0 and evaluations.'],
        conclusion='No new MineRL launch or reset authorized/executed; no inference of available budget.')
    write(H/'budget_audit.json',budget)
    matrix=[
      dict(capability='采集接近与重新定位',conclusion='必须修复专家',
           finding='现有通用定位依赖隐藏网格且不读POV；可见目标子集未通过完整单帧证据门槛。',
           repair='公开目标定位需要新视觉能力，超过最小修复；阶段1/3停止。',collect=False,evidence=['stage1_probes.json','dagger27_reuse.json']),
      dict(capability='原木掉落物拾取',conclusion='专家无法有效处理',
           finding='原木编码为通用item，nearest_drop仅肉；没有木材拾取原语或真实学生失败纠正证据。',
           repair='仅扩编码不够且引入新隐藏目标依赖；不伪称修复。',collect=False,evidence=['stage1_probes.json','phase0_census.json']),
      dict(capability='战斗撤退',conclusion='证据不足，先做小规模验证',
           finding='隐藏敌位决定动作；历史单宏位移不证明可学习闭环脱离，91031611未执行专家。',
           repair='公开威胁/路线、真实前态复现、预算授权均需先满足；本轮不启动。',collect=False,evidence=['phase0_retreat_rows.json','night_failure.json','stage4_validation.json']),
      dict(capability='受限地形导航/脱困调度',conclusion='不属于 Agent 2 工作范围',
           finding='Manager调度/退出与侧车记忆同步归Agent3；专家动作的隐藏网格/历史依赖已审计。',
           repair='不修改Manager或sidecar；转交独立调用链复现。',collect=False,evidence=['stage4_validation.json','stage1_code_audit.md']),
      dict(capability='庇护选址衔接',conclusion='复用现有数据即可',
           finding='按任务书本轮不补采；沿用M1.2及既有审核，不给新闭环能力背书。',
           repair='无。选址隐藏几何标签不擅自升级。',collect=False,evidence=['phase0_census.json','stage3_repair_decision.md']),
      dict(capability='已对准树木的收割',conclusion='复用现有数据即可',
           finding='已有真实chop/原木入包及可见前后态；无需新增普通示范。',
           repair='保留原冻结准入和split，teacher_only不直接作为DAgger。',collect=False,evidence=['phase0_reuse.json','visual_review/phase0_harvest.png'])]
    write(H/'capability_matrix.json',matrix)
    zero=[]
    for seed in [91032002,91032004]:
        q=read(D/f'collection/seed_{seed}.queries.jsonl.gz');r=[]
        for x in q:
            p=x.get('priv_before');logs=(p or {}).get('logs')
            r.append(dict(row_id=x['row_id'],tick=x['tick_before'],state=x['state_before'],
                actual_condition=x['actual_condition'],query=x['query'],rejection_reason=x['rejection_reason'],
                summary_present=p is not None,log_count=None if logs is None else len(logs)))
        assert all(x['log_count']==0 for x in r) if seed==91032004 else all(x['log_count'] is None for x in r)
        zero.append(dict(seed=seed,queries=r,proof_scope='query-boundary bounded-grid log absence' if seed==91032004 else 'insufficient archived geometry',
                         entire_world_tree_absence_proven=False,physical_reachability_proven=False))
    write(H/'zero_world_review.json',zero)
    reviews=json.loads((H/'dagger27_reuse.json').read_text());assert len(reviews)==27 and not any(r['direct_reuse'] for r in reviews)
    gates=[dict(stage=1,status='code_audit_complete',commit='9664b9bd1f481c85ffd54e9457cc69ac2e14e8e9'),
       dict(stage=2,status='history_review_complete_with_explicit_missing_evidence',commit='04a6152d72560879453762530079f5ffd3dc429f'),
       dict(stage=3,status='stopped_no_safe_minimal_repair',commit='00eda0fc0b6175d66f3bcf4c15a880b609252ae2'),
       dict(stage=4,status='offline_complete_real_capability_gate_not_passed',commit='d959fe0dbc474aa9ffb17ff9066a5d3b995b6d09'),
       dict(stage=5,status='stopped_zero_collection_capability_and_budget_gates')]
    write(H/'stage_gates.json',dict(stages=gates,new_real_starts=0,
        note='Intermediate commits contain stage prose/scripts; final payload force-includes JSON and nested runs snapshots ignored by repository-wide rules. No stage result is a claim of full capability acceptance.'))
    changes=git('diff','1f39de9','--name-only').decode().splitlines()
    assert all(p.startswith('evidence/agent2/phase2_expert_audit/') or p=='handoff/agent2_phase2_expert_audit.md' for p in changes)
    write(H/'verification.json',dict(status='audit_artifact_checks_passed',input_files=len(manifest['files']),
        input_bytes=sum(r['bytes'] for r in manifest['files']),
        byte_exact_git_blob_validation=True,controller_identical_to_dagger_copy=True,
        frozen_weights_sha256=wsha,teacher_sha256=teacher_sha,baseline_source_unchanged=True,
        dagger27_alignment_passed=True,review_counts=dict(Counter(r['verdict'] for r in reviews)),
        real_capability_acceptance=False,new_real_starts=0,scope_changes_allowed=True))
    print(json.dumps(dict(input_files=len(manifest['files']),checks='passed',reviews=dict(Counter(r['verdict'] for r in reviews)),real_starts=0)))

if __name__=='__main__':run()
