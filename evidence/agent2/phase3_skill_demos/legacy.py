"""Check old torch faces and delayed meals by source SHA. No V1 arrays in new data."""
import json,sys,shutil
from pathlib import Path
import numpy as np
from mc_rl.macros import MACROS
from .register import D,digest
from .collect import store

def inspect(root):
    out=D/'legacy'
    out.mkdir(exist_ok=True)
    rows=list(map(json.loads,Path('runs/demo/phase0_v2/annotations.jsonl').read_text().splitlines()))
    report=[]
    for x in map(json.loads,Path('runs/demo/phase0_v2/trajectories.jsonl').read_text().splitlines()):
        if not (x['task']=='eat' and x['seed'] in (3317,3412) and 'herd' in x['replay_path']
                or x['task']=='torch' and x['seed'] in (3122,3160) and x['source_decisions']<300):continue
        p=root/x['replay_path']
        q=root/x['source_path']
        assert digest(p)==x['replay_sha256'] and digest(q)==x['source_sha256']
        replay=np.load(p,allow_pickle=False)
        source=np.load(q,allow_pickle=False)
        meta=json.loads(str(replay['meta']))
        frames=replay['frames']
        t=meta['trace']
        assert np.array_equal(frames[:-1],source['pov'])
        labels=source['labels']
        assert all(t[i+1]['macro']==MACROS[j] for i,j in enumerate(labels))
        index={r['step']:r for r in rows if r['trajectory_id']==x['trajectory_id']}
        if x['task']=='eat':
            i=next(i for i,s in enumerate(t) if s['meat']>0)
            j=next(j for j,s in enumerate(t) if s['macro']=='eat')
            assert t[i]['food']==20 and t[j-1]['food']<t[j]['food']
            assert t[j-1]['hand']=='porkchop' and t[j]['meat']<t[j-1]['meat']
            assert t[i+1]['macro']=='equip_meat' and t[i+1]['hand']=='porkchop'
            assert not source['mask'][i+1:j-1,25].any() and source['mask'][j-1,25]
            key=[i-1,i,j-1]
            evidence=dict(pickup=i-1,equip=i,consume=j-1,held_at_full=True)
        else:
            i=178 if x['seed']==3122 else 125
            j=next(j for j,s in enumerate(t) if s['coal']>0)
            assert 'coal_ore' in t[i]['ray'] and t[i]['hand']=='wooden_pickaxe'
            assert t[i+1]['macro']=='chop' and t[i+1]['coal']==0
            assert t[-1]['torch']<t[-2]['torch'] and t[-2]['torch']>t[-3]['torch']
            key=[i,j-1,len(t)-3,len(t)-2]
            evidence=dict(ore_chop=i,first_coal=j-1,craft=key[-2],place=key[-1],
                pickup_macro=t[j]['macro'],pickup_attribution='inventory only, no typed entity')
        refs=[]
        for step in key:
            if step not in index:continue
            a=index[step]
            z=np.load(a['path'],allow_pickle=False)
            assert np.array_equal(z['pov'][a['row']],frames[step])
            assert labels[step]==z['labels'][a['row']]
            refs.append({k:a[k] for k in ('path','row','step','expert_action')})
        shutil.copyfile(p,out/p.name)
        report.append(dict(origin=x,replay=p.name,events=evidence,frozen=refs))
    assert len(report)==4
    store(out/'verified.json',report)
if __name__=='__main__':
    inspect(Path(sys.argv[1]))
