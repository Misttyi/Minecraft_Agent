"""Freeze unchanged CBC1.1/M1.2 dependencies, never start an environment."""
import json,subprocess,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
def main():
    paths=subprocess.check_output(['git','ls-tree','-r','--name-only','e13a777'],cwd=ROOT).decode().splitlines()
    selected=[p for p in paths if (p.startswith(('mc_rl/','scripts/','survive_day/')) and p.endswith('.py'))
        or (p.startswith('runs/bc/phase0_manager_v2/') and p.endswith('.json'))
        or p in ['runs/bc/phase1_1_bc/conditional/bc.pt','runs/bc/phase1_1_bc/dispatch.json',
            'runs/bc/phase1_1_bc/condition_map.json','runs/bc/phase1_2_manager/lock.json',
            'runs/bc/phase1_2_manager/routes.json','runs/demo/phase0_v2/package_manifest.json']]
    records=[]
    for p in selected:
        data=subprocess.check_output(['git','show','e13a777:'+p],cwd=ROOT)
        dest=H/'runtime_snapshot'/p;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():assert dest.read_bytes()==data
        else:dest.write_bytes(data)
        records.append(dict(path=p,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data)))
    (H/'runtime_inputs.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf8')
    registration=dict(status='confirmed_by_user_task_and_budget_waiver',
        user_instruction='我们先不管剩余额度，这次任务提示里没有提到剩余额度，我们不管这个',
        effect='Project remaining-budget check waived by latest user; old expenditure retained, not reset or claimed refunded.',
        entrypoint='evidence.agent2.phase2_expert_repair.runtime',
        batch_limits=dict(starts=3,macros=6000,wall_seconds=3600,concurrency=1),
        extension='One additional bounded validation of R2 clear-path fix and direct student-input capture; prior two starts retained in same cumulative ledger. No additional night-only roll-in: combat capability failed public-input audit.',
        seeds=[91032003,91031611],role='diagnostic validation; existing failed seeds, never independent validation/test split',
        student='CBC1.1+M1.2 unchanged',phase='stage4',training_updates=0,
        predecessor='a73a35998fc06e2700fe9b7b42c475b94e2eda70',
        sample_gate='Not training eligible until true failure prestate, visible target, legal correction and real progress are reviewed.',
        source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in H.glob('*.py')})
    (H/'registration.json').write_text(json.dumps(registration,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('Frozen runtime files:',len(records))
if __name__=='__main__':main()
