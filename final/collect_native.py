"""Check complete native output against game logs without editing any episode."""
from integrate import ROOT, V, RESULT, SEEDS, validate, read, save, sha
from summarize import table, compare
import re
import shutil
import sys

def collect(group):
    parent=ROOT/'native'/group
    name={'policy':'policy','control':'no_dapg_actor'}[group]
    source=parent/'results'/(name+'.json')
    report=read(source)
    rows=validate(report)
    out=V/'evidence/agent1'/group
    out.mkdir(exist_ok=True,parents=True)
    logs=sorted((parent/'logs').glob('mc_*.log'),key=lambda p:p.stat().st_mtime)
    assert len(logs)==len(SEEDS)
    events=[]
    for row,path in zip(rows,logs):
        text=path.read_text(errors='replace')
        assert 'SERVER enter state: RUNNING' in text
        assert not re.search(r'Killed\s+\$cmd|OutOfMemoryError',text)
        death=re.search(r'\[Server thread/INFO\]: MineRLAgent0 ((?!joined|\[local)[^\n]+)',text)
        end='Mission ended for reason:' in text or 'MISSION_ENDED' in text or 'WAITING_FOR_AGENTS_TO_QUIT' in text
        if not death and not end:
            raise ValueError((path,text[-500:]))
        assert not (death and row['completed_day'])
        events.append(dict(seed=row['seed'],steps=row['survival_steps'],completed=row['completed_day'],
            native_alive=row['alive'],native_life=row['life'],native_food=row['food'],
            server_death=death.group(1) if death else '',log=path.name,sha256=sha(path)))
        shutil.copyfile(path,out/path.name)
    console=(parent/'run.log').read_text(errors='replace')
    warnings=[s for s in console.splitlines() if 'Failed to take a step' in s]
    assert all('NoneType' in w for w in warnings)
    deaths=sum(bool(r['server_death']) for r in events)
    assert len(warnings)<=deaths and 'Connection reset by peer' not in console
    shutil.copyfile(parent/'run.log',out/'run.log')
    table(name+'_terminal.csv',events)
    save(out/'audit.json',dict(group=name,sha256=sha(source),n=len(rows),warnings=len(warnings),
        server_deaths=deaths,median=report['median_survival_steps'],completed=report['completed_day_count'],
        action_repeat=1,episodes=events))
    dest=RESULT/source.name
    if dest.exists() and sha(dest)!=sha(source):
        raise FileExistsError(dest)
    shutil.copyfile(source,dest)
    assert sha(dest)==sha(source)
    print(name,report['median_survival_steps'],report['completed_day_count'],len(warnings))
    print([(r['seed'],r['steps'],r['native_alive'],r['server_death']) for r in events])

if __name__=='__main__':
    for group in sys.argv[1:]:
        collect(group)
    compare()
