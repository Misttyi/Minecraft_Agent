"""Separate the native, baseline, and specialist records. Missing evidence stays blank."""
import csv
import gzip
import json
import shutil
from integrate import V, RESULT, ROOT, read, save, SEEDS, BASE, sha, ACTOR, validate

OUT = V/'evidence/agent1'
EV = V/'evidence/agent4/v15'

def table(name, rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def skills():
    data = read(EV/'status.json')['results']
    assert len(data)==100 and all(r['weights']==ACTOR for r in data)
    rows=[]
    for row in data:
        if row['task']!='survive_day':continue
        seed=row['seed']
        path=EV/'traces'/f'survive_day_{seed}_v15.jsonl.gz'
        assert sha(path)==row['trace_sha256']
        with gzip.open(path) as f:
            trace=[json.loads(line) for line in f]
        assert trace[-1]['end']==row['ticks']
        def first(key):
            return next((r['end'] for r in trace if r[key]>0),None)
        meal=next((r['end'] for r in trace if r['action']=='eat' and r['food']>r['food_before']
                   and r['meat']<r['meat_before']),None)
        assert bool(meal)==bool(row['events'].get('ate'))
        rows.append(dict(seed=seed,log=first('log'),planks=first('planks'),stick=first('stick'),
            table=first('crafting_table'),sword=first('wooden_sword'),pickaxe=first('wooden_pickaxe'),
            meat=first('meat'),ate=meal,shelter=row['milestones'].get('shelter'),
            completed_at_end=row['ticks'] if row['alive_23800'] else None,
            end=row['ticks'],trace=path.relative_to(V).as_posix()))
    assert [r['seed'] for r in rows]==SEEDS
    table('specialist_chain.csv',rows)
    counts={k:sum(r[k] is not None for r in rows) for k in list(rows[0])[1:-2]}
    summary=dict(protocol='specialist only, 10 in-sample survival worlds',n=10,counts=counts,
                 ordered_full_chain=sum(all(r[k] for k in counts) and
                    [r[k] for k in counts]==sorted(r[k] for k in counts) for r in rows))
    save(OUT/'specialist_chain.json',summary)
    print('specialist',summary)
    (RESULT/'replay').mkdir(exist_ok=True,parents=True)
    shutil.copyfile(EV/'replay.html',RESULT/'replay/specialist_highlights.html')

def compare():
    arms=BASE+['no_dapg_actor','policy']
    rows=[]
    for arm in arms:
        file=RESULT/(arm+'.json')
        if not file.exists():continue
        d=read(file)
        episodes=validate(d)
        rows.append(dict(arm=arm,median=d['median_survival_steps'],completed=d['completed_day_count'],
            total=len(episodes),**{str(r['seed']):r['survival_steps'] for r in episodes},sha256=sha(file)))
    table('comparison.csv',rows)
    print([(r['arm'],r['median'],r['completed']) for r in rows])
    if len(rows)!=5:return
    ctrl,policy=rows[-2:]
    paired=[dict(seed=s,policy=policy[str(s)],control=ctrl[str(s)],
                 delta=policy[str(s)]-ctrl[str(s)]) for s in SEEDS]
    table('paired.csv',paired)
    save(OUT/'comparison.json',dict(arms=rows,median_delta=policy['median']-ctrl['median'],
         completion_delta=policy['completed']-ctrl['completed'],differences=paired,
         threshold=23800,pov_size=[64,64],action_repeat=1,in_sample=True,actor=ACTOR))

if __name__=='__main__':
    skills()
    compare()
