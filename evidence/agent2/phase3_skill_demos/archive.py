"""Read the V2 supplement at 1f39de9, never edit it. Preserve native step numbers."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
from mc_rl.macros import MACROS
from .register import D,digest
from .collect import encode,store

# Half-open macro ranges. Include misses, non-food objects and off-screen turns.
WINDOWS={
    720102:[(641,680)],720104:[(946,981)],720105:[(740,790),(884,891)],
    720107:[(891,924),(960,967)],720108:[(856,884)],
    720109:[(1024,1058),(1127,1134)],720117:[(793,817),(1095,1100)],
    720121:[(1046,1067),(1118,1123)]}

def extract(root):
    for x in map(json.loads,Path('runs/demo/phase0_v2/trajectories.jsonl').read_text().splitlines()):
        seed=x['seed']
        if seed not in WINDOWS: continue
        assert x['official_layout']=='phase0.v2' and x['task']=='survive_day'
        for f,h in [('source_path','source_sha256'),('boundary_source','boundary_sha256'),('replay_path','replay_sha256')]:
            assert digest(root/x[f])==x[h],x[f]
        a=np.load(root/x['source_path'],allow_pickle=False)
        b=np.load(root/x['boundary_source'],allow_pickle=False)
        parent=(root/x['source_path']).parent
        ids=sorted({i for start,end in WINDOWS[seed] for i in range(start,end+1)})
        frames={}
        for k in ('vec','pov','mask'):
            frames[k]=b[k][ids]
            assert np.array_equal(a[k][ids],frames[k])
        labels=a['labels']
        # Add provenance for tool acquisition even when the selected window starts later.
        prefix=[(i,MACROS[l]) for i,l in enumerate(labels[:ids[0]]) if MACROS[l] in
                ('craft_sword','equip_sword','craft_table','place_table','craft_stick')]
        rows=[]
        grids=[]
        for i in ids:
            path=parent/'boundaries'/('%06d.json'%i)
            src=json.loads(path.read_text('utf8'))
            data=src['diagnostic']
            grids.append(np.asarray(data['priv']['grid'],dtype=np.int8).reshape(-1))
            raw=np.load(path.with_suffix('.npz'),allow_pickle=False)
            assert all(np.array_equal(raw[k],frames[k][len(rows)]) for k in frames)
            rows.append(dict(step=i,state=src['state'],ray=data['priv']['ray'],packet=data['packet'],
                             previous=src['macro'],hash=digest(path),action=MACROS[labels[i]]))
        for r,n in zip(rows,rows[1:]):
            if r['step']+1==n['step']: assert r['action']==n['previous']
        out=D/'reuse'/str(seed)
        out.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(out/'frames.npz',**frames,grid=np.stack(grids),steps=np.array(ids))
        with gzip.open(out/'boundaries.jsonl.gz','wt') as f:
            for r in rows: f.write(encode(r)+'\n')
        store(out/'origin.json',dict(x,ranges=WINDOWS[seed],tool_history=prefix))
        print(seed,x['split'],len(ids),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('supplement',type=Path)
    extract(parser.parse_args().supplement)
