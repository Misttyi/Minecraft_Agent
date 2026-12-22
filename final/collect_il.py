"""Audit complete, unmodified ten-world reports. Does not launch or import the game."""
import csv
import gzip
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from integrate import BASE, ROOT, RESULT, SEEDS, V, read, save, sha, validate, verify

OUT=V/'evidence/agent1/il_comparison'
ARMS=('bc11','dagger14')
ITEMS=('log','planks','stick','crafting_table','wooden_sword','wooden_pickaxe','meat','coal','torch')


def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() and sha(dst)!=sha(src):
        raise FileExistsError(dst)
    shutil.copyfile(src,dst)
    assert sha(src)==sha(dst)


def table(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_logs(parent):
    by_seed={}
    for path in (parent/'logs').glob('mc_*.log'):
        text=path.read_text(errors='replace')
        seeds=set(re.findall(r'<DefaultWorldGenerator seed="(\d+)"',text))
        assert len(seeds)==1,(path,seeds)
        seed=int(next(iter(seeds)))
        assert seed not in by_seed and 'SERVER enter state: RUNNING' in text
        assert '<Width>64</Width><Height>64</Height>' in text
        assert 'timeLimitMs="1200000"' in text and 'mode="Survival"' in text
        assert not re.search(r'Killed\s+\$cmd|OutOfMemoryError',text)
        death=re.search(r'\[Server thread/INFO\]: MineRLAgent0 ((?!joined|\[local)[^\n]+)',text)
        assert death or any(s in text for s in ('Mission ended for reason:', 'MISSION_ENDED','WAITING_FOR_AGENTS_TO_QUIT')),path
        by_seed[seed]=(path,death.group(1).strip() if death else '')
    assert set(by_seed)==set(SEEDS)
    return by_seed


def inspect(name):
    parent=ROOT/'native'/(name+('_recovery' if name=='bc11' else '_native'))
    source=parent/'results'/(name+'.json')
    report=read(source)
    rows=validate(report)
    meta=read(parent/'protocol.json')
    assert meta['name']==name and meta['seeds']==SEEDS
    assert not meta['training'] and not meta['dapg'] and meta['action_repeat']==1
    assert meta['evaluate_sha256']==sha(V/'survive_day/eval.py')
    assert meta['script_sha256']==sha(V/'scripts/evaluate_il.py')
    if 'adapter_sha256' in meta:
        assert meta['adapter_sha256']==sha(V/'scripts/evaluate_il_recovery.py')
    for folder,digest in meta['checkpoint_sha256'].items():
        assert sha(V/'runs/bc'/folder/'bc.pt')==digest
    console=(parent/'run.log').read_text(errors='replace')
    assert 'NATIVE_OK '+name in console and not any(
        e in console for e in ('Connection reset by peer','OutOfMemoryError','Traceback (most recent call last)'))
    warnings=[line for line in console.splitlines() if 'Failed to take a step' in line]
    by_seed=verify_logs(parent)
    traces=defaultdict(list)
    with (parent/'boundaries.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            traces[r['world']].append(r)
    assert set(traces)==set(range(1,11))
    adaptations=Counter(int(line.split()[1]) for line in console.splitlines()
                        if line.startswith('M13_ACTIVE_RECOVERY '))
    terminal=[]
    skills=[]
    for i,ep in enumerate(rows,1):
        seed=ep['seed']
        steps=ep['survival_steps']
        path,death=by_seed[seed]
        assert not (death and ep['completed_day'])
        records=traces[i]
        ticks=[r['tick'] for r in records]
        assert ticks==sorted(set(ticks)) and ticks[0]==0 and ticks[-1]<steps
        wait=steps-ticks[-1] if records[-1].get('death_wait') else 0
        if wait:
            assert death and not ep['completed_day']
            records=records[:-1]
        sources=Counter(r['source'] for r in records)
        assert sources['sampled']==0
        terminal.append(dict(arm=name,seed=seed,steps=steps,completed=ep['completed_day'],
             raw_alive=ep['alive'],raw_life=ep['life'],server_death=death,
             waiting_noops=wait,recovery_reads=adaptations[i],
             macros=len(records),old_recorder_limit_reached=len(records)>=meta['original_record_limit'],
             sources=json.dumps(dict(sources)),log=path.name,log_sha256=sha(path)))
        first={k:next((r['tick'] for r in records if (r['state'].get(k) or 0)>0),None) for k in ITEMS}
        meal=next((b['tick'] for a,b in zip(records,records[1:]) if a['action']=='eat'
              and (a['state']['meat']>b['state']['meat'] or a['state']['food']<b['state']['food'])),None)
        placed=next((b['tick'] for a,b in zip(records,records[1:]) if a['action']=='place_torch'
              and a['state']['torch']>b['state']['torch']),None)
        skills.append(dict(arm=name,seed=seed,**first,ate=meal,torch_placed=placed,first_seal_count=next(
            (r['tick'] for r in records if r['sealed']>0),None),completed=ep['completed_day']))
    deaths=sum(bool(t['server_death']) for t in terminal)
    assert len(warnings)<=deaths and all('NoneType' in w for w in warnings),warnings
    dest=OUT/name
    dest.mkdir(parents=True,exist_ok=True)
    for path,_ in by_seed.values():
        copy(path,dest/path.name)
    for f in ['protocol.json','run.log']:
        copy(parent/f,dest/f)
    with (parent/'boundaries.jsonl').open('rb') as src,gzip.open(dest/'boundaries.jsonl.gz','wb') as gz:
        shutil.copyfileobj(src,gz)
    with gzip.open(dest/'boundaries.jsonl.gz','rb') as gz:
        assert gz.read()==(parent/'boundaries.jsonl').read_bytes()
    table(dest/'terminal.csv',terminal)
    table(dest/'observed_items.csv',skills)
    audit=dict(arm=name,report_sha256=sha(source),boundary_sha256=sha(parent/'boundaries.jsonl'),
               deaths=deaths,step_warnings=len(warnings),observed_items={k:sum(r[k] is not None for r in skills)
               for k in (*ITEMS,'ate','torch_placed','first_seal_count')},terminal=terminal)
    save(dest/'audit.json',audit)
    copy(source,RESULT/source.name)
    print(name,report['median_survival_steps'],report['completed_day_count'],deaths,audit['observed_items'])


def compare():
    arms=[]
    for name in [*BASE,*ARMS,'no_dapg_actor','policy']:
        path=RESULT/(name+'.json')
        report=read(path)
        rows=validate(report)
        arms.append(dict(arm=name,median=report['median_survival_steps'],
            completed=report['completed_day_count'],total=len(rows),
            **{str(r['seed']):r['survival_steps'] for r in rows},sha256=sha(path)))
    table(OUT/'comparison_7.csv',arms)
    save(OUT/'comparison_7.json',dict(seeds=SEEDS,action_repeat=1,pov_size=[64,64],threshold=23800,arms=arms))
    table(OUT/'paired_il.csv',[dict(seed=s,**{r['arm']:r[str(s)] for r in arms},
        dagger14_minus_bc11=arms[4][str(s)]-arms[3][str(s)],
        v15_minus_dagger14=arms[-1][str(s)]-arms[4][str(s)]) for s in SEEDS])


def bundle():
    out=ROOT/'agent1_il_comparison.zip'
    with ZipFile(out,'w',ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():
                z.write(p,p.relative_to(V).as_posix())
        for name in [*BASE,*ARMS,'no_dapg_actor','policy']:
            z.write(RESULT/(name+'.json'),'results/'+name+'.json')
        for f in ['scripts/evaluate_il.py','scripts/evaluate_il_recovery.py','handoff/agent1_il.md']:
            z.write(V/f,f)
        for f in ['run_il.py','run_il_recovery.py','run.sh','serial.py','collect_il.py','integrate.py']:
            z.write(ROOT/f,'final/'+f)
    with ZipFile(out) as z:
        assert z.testzip() is None
        print(out,len(z.namelist()),sha(out))


if __name__=='__main__':
    assert __debug__
    verify()
    for name in sys.argv[1:] or ARMS:
        assert name in ARMS
        inspect(name)
    for failed in ('bc11','bc11_native'):
        parent=ROOT/'native'/failed
        if (parent/'run.log').exists() and not (parent/'results/bc11.json').exists():
            for filename in ('run.log','protocol.json'):
                copy(parent/filename,OUT/'excluded'/failed/filename)
    if all((OUT/n/'audit.json').exists() for n in ARMS):
        compare()
        if (V/'handoff/agent1_il.md').exists():
            bundle()
