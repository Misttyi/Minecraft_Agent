"""Freeze world-level partitions before opening MineRL."""
import hashlib, json, re, sqlite3, subprocess
from pathlib import Path

D = Path(__file__).parent
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def register():
    held = {11,23,47,83,149,211,307,401,503,607,91032401,91032402}
    held.update(range(720100,720124))
    files = {}
    for name in ['phase2_dagger_1_1/locks/seed_roster.json','phase2_dagger_1_2/protocol.json',
                 'phase2_dagger_1_2/budget.json','phase2_dagger_1_1/budget_summary.json',
                 'phase2_dagger/budget_summary.json']:
        p = Path('runs/bc')/name
        files[str(p.as_posix())] = digest(p)
        held.update(map(int,re.findall(r'(?<!\w)\d{3,9}(?!\w)',p.read_text('utf8'))))
    for p in Path('runs/bc').glob('phase2*/budget.sqlite'):
        with sqlite3.connect(p.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:
            for line in db.iterdump():
                held.update(map(int,re.findall(r'\b\d{8}\b',line)))
        files[p.as_posix()] = digest(p)
    for l in Path('runs/demo/phase0_v2/trajectories.jsonl').read_text().splitlines():
        held.add(json.loads(l)['seed'])
    for ref in ['HEAD','origin/agent4-dapg','agent2/phase2-expert-audit','83fbc808']:
        r=subprocess.run(['git','grep','-Il','962417',ref,'--','*.md','*ledger*','*protocol*','*roster*','*budget*','*seed*','*attempt*.jsonl'],stdout=subprocess.PIPE)
        assert r.returncode==1,r.stdout
    roster=[dict(seed=96241700+i,split='validation' if i%3==2 else 'train') for i in range(1,25)]
    assert not any(x['seed'] in held for x in roster)
    with (D/'protocol.json').open('x') as f:
        json.dump(dict(base='ce8c649f10cd74a59cb5906618cfd37c443268ae',request='83fbc8083446680571392b28fb2cf68e730b1240',
            agent4='758e29ab33d9e6ba5ae0b36b9ab59bec0134c195',agent4_exclude_range=[1000,1999],
            exclusion_superset=sorted(held),frozen_files=files,roster=roster,
            limits=dict(starts=16,resets=24,decisions=8000),sources={p:digest(p) for p in [
            'mc_rl/privileged.py','mc_rl/task_env.py','mc_rl/tasks.py','mc_rl/macros.py','mc_rl/features.py',
            'evidence/agent2/phase0_v2_supplement/controller.py','runs/bc/phase1_1_bc/condition_map.json','runs/demo/phase0_v2/schema.json']}),f,indent=2)
if __name__=='__main__':
    register()
