"""Derived evidence only. Original receipts and traces stay immutable."""
from collections import Counter,defaultdict
import csv, json
from .data import D,read,readlines
from .register import digest
from .collect import encode

def csvfile(name,records):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)

def dump(name,obj):
    (D/name).write_bytes((json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False)+'\n').encode())

def report():
    side=readlines(D/'decisions.jsonl.gz')
    receipts=[read(p) for p in sorted((D/'raw').glob('*/receipt.json'))]
    assert all(m['closed'] for m in receipts)
    runs=[m for m in receipts if m['started_actions']]
    ledger=[]
    for m in receipts:
        s=m.get('summary',{})
        ledger.append(dict(seed=m['seed'],split=m['split'],task=m['task'],started=int(m['started_actions']),
            decisions=m['decisions'],ticks=m['ticks'],reason=m['reason'],score=s.get('score'),success=s.get('success'),
            points=encode(m.get('points',{})),life=s.get('life'),food=s.get('food'),
            collector=m['collector'],expert=m.get('teacher')))
    csvfile('ledger.csv',ledger)
    counts={}
    for task in ('hunt','eat','torch'):
        subset=[r for r in runs if r['task']==task]
        counts[task]=dict(attempts=len(subset),success=sum(int(r['summary']['success']) for r in subset),
            pickup=sum(int('meat1' in r['points'] and r['points']['meat1'][1]>0) for r in subset),
            light=sum(int('light' in r['points'] and r['points']['light'][1]>0) for r in subset))
    dump('budget.json',dict(resets_reserved=len(receipts),spawn_observed=sum(m['reason']!='watcher_pid_collision_before_world' for m in receipts),
         no_action_screen=sum(m['reason']=='screen' for m in receipts),launch_failure=sum(m['reason']=='watcher_pid_collision_before_world' for m in receipts),
         starts=len(runs),decisions=sum(m['decisions'] for m in runs),ticks=sum(m['ticks'] for m in runs),
         real_evaluations=0,student_interactions=0,optimizer_updates=0,controlled=0,mock=0,
         tasks=counts,classes=Counter(r['learnability'] for r in side)))
    coverage=defaultdict(list)
    summary=[]
    for seed in sorted({r['seed'] for r in side}):
        rows=[r for r in side if r['seed']==seed]
        first=rows[0]
        for r in rows:
            if r['learnability']=='current':
                k=r['split'],r['condition'],r['source'],bool(r['frozen_ref']),r['resource_route_required']
                coverage[k].append(seed)
        def steps(pred):
            return [r['step'] for r in rows if pred(r)]
        def delta(r,k):
            return r['evidence']['delta'].get(k,0)
        events={}
        for r in rows:
            a=r['executed_action']
            if a.startswith(('equip','craft','place')) or a in ('attack','eat'):
                events.setdefault(a,[]).append(r['step'])
        gains={k:steps(lambda r:delta(r,k)>0) for k in ('beef','mutton','porkchop','chicken','rabbit','coal','torch','cobblestone','log')}
        visible=steps(lambda r:r['evidence']['visible_geometry'] and any(x['name'] in ('Cow','Pig','Sheep','Chicken','Rabbit') for x in r['evidence']['visible_geometry']))
        first_hunt=next((r['step'] for r in rows if r['skill_id']=='hunting'),None)
        trace=dict(seed=seed,task=first['task'],source=first['source'],split=first['split'],macros=events,
            first_hunt=first_hunt,first_projected_prey=visible[0] if visible else None,
            first_reviewed_prey=next((r['step'] for r in rows if r['target_visible'] and r['resource']=='animal'),None),
            visible_preframes=steps(lambda r:r['target_visible']),inventory_gains=gains,
            hp_deltas=[dict(step=r['step'],hits=r['evidence']['hp_changes']) for r in rows if r['evidence'].get('hp_changes')],
            meal_deltas=[dict(step=r['step'],hand=r['before']['hand'],delta=r['evidence']['delta']) for r in rows if r['executed_action']=='eat'],
            coal_ray=steps(lambda r:r['evidence']['ray'].get('type')=='coal_ore'),
            removed_ore=steps(lambda r:r['executed_action']=='chop' and r['evidence']['ray'].get('type')=='coal_ore' and r['evidence']['block_after']==1),
            coal_no_stick=steps(lambda r:r['before']['coal'] and not r['before']['stick']),
            full_no_eat=steps(lambda r:r['before']['meat'] and r['before']['food']==20 and not r['course_mask'][25]),
            torch_visible_after_place=steps(lambda r:r['executed_action']=='place_torch' and delta(r,'torch')<0 and r['evidence']['torch_cells']),
            retained=steps(lambda r:r['learnability']=='current'),rejected=Counter(r['reason'] for r in rows if r['learnability']!='current'))
        summary.append(trace)
    dump('events.json',summary)
    csvfile('coverage.csv',[dict(split=k[0],condition=k[1],source=k[2],overlap=int(k[3]),resource_route=int(k[4]),
                 rows=len(v),worlds=len(set(v)),seeds=' '.join(map(str,sorted(set(v))))) for k,v in sorted(coverage.items())])
    csvfile('rejections.csv',[dict(seed=r['seed'],step=r['step'],action=r['executed_action'],grade=r['learnability'],reason=r['reason'])
                               for r in side if r['learnability']!='current'])
    return counts

def checksums():
    lines=[]
    for p in sorted(D.rglob('*')):
        if (not p.is_file() or '__pycache__' in p.parts or p.name in
            ('go','.reserve','trace.jsonl','SHA256SUMS') or p.suffix=='.pyc'):continue
        lines.append(digest(p)+'  '+p.relative_to(D).as_posix()+'\n')
    (D/'SHA256SUMS').write_bytes(''.join(lines).encode())

if __name__=='__main__':
    print(report())
    checksums()
