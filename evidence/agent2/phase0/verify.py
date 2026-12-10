"""Strict provenance/row validator and adversarial checks for phase0.v1."""
import argparse
import copy
import math
from collections import defaultdict, Counter
import numpy as np
from evidence.agent2.phase0.common import *
from evidence.agent2.phase0.build import label
from mc_rl.macros import MACROS, NUM_MACROS
from mc_rl.features import VECTOR_NAMES, HAND_ITEMS, task_of_vectors, vector_size
from mc_rl.tasks import TASK_INDEX
from survive_day.constants import INVENTORY_ITEMS

def check(ok, message):
    if not ok: raise ValueError(message)

def array_check(d, task):
    n=len(d['labels'])
    for key,shape,dtype in [('pov',(n,64,64,3),'uint8'),('vec',(n,61),'float32'),('mask',(n,33),'bool'),('labels',(n,),'int64')]:
        check(d[key].shape==shape and d[key].dtype==np.dtype(dtype), 'dtype/shape:'+key)
    check(np.isfinite(d['vec']).all(), 'nonfinite vectors')
    check(np.all((d['labels']>=0)&(d['labels']<NUM_MACROS)), 'action range')
    check(d['mask'][np.arange(n),d['labels']].all(), 'illegal label under pre-mask')
    check((task_of_vectors(d['vec'])==TASK_INDEX[task]).all(), 'task one-hot mismatch')

def verify(root, mutation=None, load=True):
    check(vector_size()==61 and NUM_MACROS==33,'runtime contract')
    ts=rows(root/'trajectories.jsonl'); ws=rows(root/'windows.jsonl'); anns=rows(root/'annotations.jsonl')
    if mutation=='duplicate': ws.append(copy.deepcopy(ws[0]))
    if mutation=='leak': ts[0]['seed']=11
    if mutation=='offset': anns[0]['tick_after']+=1
    tr={x['trajectory_id']:x for x in ts}; check(len(tr)==len(ts),'duplicate trajectory')
    by_world={}; forbidden_seeds=forbidden(); cache={}
    for x in ts:
        check(x['schema_version']==SCHEMA,'schema version')
        check(type(x['seed']) is int and x['seed']>=0,'seed type')
        check(x['seed'] not in forbidden_seeds,'leaked forbidden seed')
        check(x['split'] in ('train','validation','diagnostic'),'split')
        side=x.get('allocated_split',x['split'])
        check(side in ('train','validation'),'unknown world allocation')
        check(by_world.setdefault(x['seed'],side)==side,'cross-world split leak')
        check(x['world_id']==f"minerl:{x['seed']}",'world id')
        check(x['trajectory_id']==f"{x['world_id']}/{x['task']}/{x['source_sha256']}",'trajectory id')
        src=ROOT/x['source_path']; rp=ROOT/x['replay_path']
        check(sha(src)==x['source_sha256'] and sha(rp)==x['replay_sha256'],'source/replay sha')
        check('mock' not in x['source_path'].lower() and 'mock' not in x['replay_path'].lower(),'mock source')
        d=arrays(src); t,frames,m=replay(rp); n=len(d['labels']);array_check(d,x['task'])
        check(m.get('seed')==x['seed'],'replay seed identity')
        recorded_task=m.get('task',m.get('episode',{}).get('task'))
        if recorded_task is not None: check(recorded_task==x['task'],'replay task identity')
        recorded_setup=set(m.get('setup',[]))|{j-1 for j,r in enumerate(t) if j and r.get('lesson_stage')=='setup_departure'}
        check(x['setup_ranges']==runs(recorded_setup),'setup provenance mismatch')
        check(n==x['source_decisions'] and len(t)==len(frames)==n+1,'boundary count')
        check(np.all(np.diff([r['ticks'] for r in t])>0),'nonmonotonic ticks')
        check(t[0]['macro']=='reset' and not any(r['macro']=='reset' for r in t[1:]),'internal reset')
        check(np.array_equal(d['pov'],frames[:-1]),'pre-frame mismatch')
        check([MACROS[int(a)] for a in d['labels']]==[r['macro'] for r in t[1:]],'action/post-state alignment')
        # Cross-check pre-vectors against independently recorded scalar states.
        for j,(field,scale) in enumerate(VECTOR_NAMES):
            ids=[i for i,r in enumerate(t[:-1]) if r.get(field) is not None]
            values=np.asarray([t[i][field] for i in ids])/scale
            check(np.allclose(d['vec'][ids,j],np.clip(values,-4,4),atol=2e-6),f'pre-state mismatch {field}')
        for j,field in enumerate(INVENTORY_ITEMS,18):
            ids=[i for i,r in enumerate(t[:-1]) if field in r]
            values=np.log1p(np.maximum(0,[t[i][field] for i in ids]))/3
            check(np.allclose(d['vec'][ids,j],values,atol=2e-6),'inventory pre-state mismatch')
        cache[x['trajectory_id']]=(d,t,frames)
    amap=defaultdict(list)
    for a in anns: amap[a['path']].append(a)
    seen=defaultdict(set); counts=Counter(); paths=set()
    for w in ws:
        check(w['schema_version']==SCHEMA,'window schema')
        check(w['trajectory_id'] in tr,'unknown trajectory')
        x=tr[w['trajectory_id']]; raw,t,frames=cache[w['trajectory_id']]
        check(w['split']==x['split'] and w['split'] in ('train','validation'),'window split mismatch')
        a,b=w['start'],w['stop'];check(type(a)is int and type(b)is int and 0<=a<b<=len(raw['labels']),'window bounds')
        ids=set(range(a,b));check(not ids&seen[w['trajectory_id']],'duplicate source interval');seen[w['trajectory_id']]|=ids
        check(w['path'] not in paths,'duplicate window path');paths.add(w['path'])
        setup={j for lo,hi in x['setup_ranges'] for j in range(lo,hi)};check(not ids&setup,'setup included')
        p=ROOT/w['path'];check(sha(p)==w['sha256'],'slice SHA')
        with np.load(p,allow_pickle=False) as f: check(set(f.files)==set(KEYS),'four keys only')
        d=arrays(p)
        if mutation=='mask': d['mask'][0,d['labels'][0]]=False
        array_check(d,x['task'])
        check(all(np.array_equal(d[k],raw[k][a:b]) for k in KEYS),'source slice mismatch')
        annotations=amap[w['path']];check(len(annotations)==b-a,'annotation count')
        for row,ann in enumerate(annotations):
            i=a+row
            check(ann['schema_version']==SCHEMA and ann['row']==row and ann['step']==i,'row alignment')
            check(ann['trajectory_id']==x['trajectory_id'] and ann['world_id']==x['world_id'],'annotation identity')
            check(type(ann['expert_action'])is int and ann['expert_action']==int(d['labels'][row]),'annotation action')
            check(ann['tick_before']==int(t[i]['ticks']) and ann['tick_after']==int(t[i+1]['ticks']),'post-state offset')
            check(ann['skill_id'] in VOCAB and ann['phase_id'] in VOCAB[ann['skill_id']].split(),'vocabulary')
            check(all(ann[k] is None or type(ann[k])is bool for k in ('progress','success','failure')),'tri-state boolean')
            check(not (ann['success'] is True and ann['failure'] is True),'success/failure conflict')
            check(isinstance(ann['evidence'],list) and all(isinstance(s,str) for s in ann['evidence']),'evidence type')
            expected=label(t,i,x['task'])
            check(expected is not None and all(ann[k]==v for k,v in expected.items()),'annotation/event not reproducible')
        counts[w['split']]+=b-a
    check(set(amap)==paths,'orphan annotations')
    for split in ('train','validation'):
        listed=(root/(split+'.txt')).read_text(encoding='utf-8').splitlines()
        check(len(listed)==len(set(listed)) and set(listed)=={w['path'] for w in ws if w['split']==split},'manifest mismatch')
        if load:
            from mc_rl.imitation import load_demos
            data=load_demos([str(ROOT/p) for p in listed]);check(len(data['labels'])==counts[split],'production loader count')
    return dict(counts)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='runs/demo/phase0_v1');p.add_argument('--negative',choices=['duplicate','leak','mask','offset']);p.add_argument('--skip-loader',action='store_true');args=p.parse_args()
    print(verify(ROOT/args.root,args.negative,not args.skip_loader))
