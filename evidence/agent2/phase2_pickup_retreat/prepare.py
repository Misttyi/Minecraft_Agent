import json,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
def main():
    r=dict(status='authorized_by_user_continue_with_prior_budget_waiver',
        user_instruction='继续把本轮范围内能做的做完，优先完成学生真实拾取失败前态的纠正补采，以及可见威胁下的夜间撤退验证。',
        prior_commit='b438fbd0077d2a8c7dd83fc338d66dd9c19bb9aa',
        prior_spend=dict(starts=5,macros=225,ticks=3560),project_remaining_balance_gate='waived by earlier explicit user instruction',
        limits=dict(starts=5,macros=10000,wall_seconds=4800,concurrency=1),
        extension='Keep failed reset01 charged; add exactly one pickup verification after night, replacing its lost opportunity. Macro/time/concurrency caps unchanged. Earlier run registrations retained.',
        seeds=dict(pickup=[91032003],night=[91031611]),
        entrypoint='evidence.agent2.phase2_pickup_retreat.runtime',student='CBC1.1+M1.2 unchanged',
        pickup=dict(max_ticks=6000,max_macros=1000,first_takeover='visible typed log and concrete student failure; no prior tree intervention',
            success='inventory log increase after actual correction',max_expert_macros=48),
        night=dict(max_ticks=23800,max_macros=3000,first_takeover='night>=13000; current-view hostile plus actual damage or blocked moves',
            success='>=2 block displacement; nearest hostile>=8 blocks and no further life loss for96 ticks',
            stop='4 consecutive expert macros <.15 horizontal displacement, abstention,48 expert macros,death,cap'),
        training_gate='actual model POV/vec/mask/condition, independent pixel review, genuine failure and actual effect; teacher continuations excluded',
        isolation='91031611 is historical evaluation seed: validation-only, never training;91032003 collection seed only.',
        no_world_manipulation=True,training_updates=0,
        source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in H.glob('*.py')})
    (H/'registration.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
