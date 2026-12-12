"""Replay readers shared by the builder and read-only audit."""
import gzip, json, hashlib
import numpy as np
from .register import D

def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()

def read(p):
    return json.loads(p.read_text('utf8'))

def readlines(p):
    with (gzip.open(p,'rt',encoding='utf8') if p.suffix=='.gz' else p.open(encoding='utf8')) as f:
        return [json.loads(line) for line in f]

def world(folder):
    z=np.load(folder/'frames.npz',allow_pickle=False)
    inputs={k:z[k] for k in ('pov','vec','mask','grid')}
    if (folder/'origin.json').exists():
        m=read(folder/'origin.json')
        b=readlines(folder/'boundaries.jsonl.gz')
        assert list(z['steps'])==[r['step'] for r in b]
        pairs=[(j,r['step'],r['action'],{'intent':'archive'},r,n)
               for j,(r,n) in enumerate(zip(b,b[1:])) if n['step']==r['step']+1]
    else:
        m=read(folder/'receipt.json')
        b=[read(folder/'spawn.json')]
        pairs=[]
        for r in readlines(folder/'trace.jsonl.gz'):
            j=len(pairs)
            assert r['step']==j and r['tick_before']==b[-1]['state']['ticks'] and r['tick_after']==r['after']['state']['ticks']
            pairs.append((j,j,r['action'],r['meta'],b[-1],r['after']))
            b.append(r['after'])
        assert len(pairs)==m['decisions']
    assert all(len(v)==len(b) for v in inputs.values())
    return m,inputs,pairs

def folders():
    for p in sorted((D/'raw').glob('*/receipt.json')):
        m=read(p)
        if m['closed'] and m['decisions']: yield p.parent
    for p in sorted((D/'reuse').glob('*/origin.json')):
        yield p.parent

