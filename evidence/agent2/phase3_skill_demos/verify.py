"""Read-only verification. Run from repository root with Python >=3.8 and numpy."""
import hashlib,json,sys
from collections import Counter,defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from mc_rl.features import vectorize
from mc_rl.macros import MACROS,action_mask,expand
from mc_rl.tasks import TaskTracker,TASK_INDEX,get_task
from .register import D,digest
from .data import read,readlines,world,folders,sha

def validate_npz(z):
    assert set(z.files)=={'pov','vec','mask','labels'}
    n=len(z['labels'])
    assert n>0
    for k,shape,dtype in [('labels',(n,),np.int64),('mask',(n,33),np.bool_),
                          ('vec',(n,67),np.float32),('pov',(n,64,64,3),np.uint8)]:
        a=z[k]
        assert a.shape==shape and a.dtype==dtype,k
    y=z['labels']
    assert np.isfinite(z['vec']).all() and z['mask'].any(1).all()
    assert (y>=0).all() and (y<33).all() and z['mask'][np.arange(n),y].all()

def replay(m,x,pairs):
    task=get_task(m['task'])
    tracker=TaskTracker(task)
    mem=SimpleNamespace(ticks=0,sealed=0)
    tracker.start(pairs[0][4]['state'],mem)
    for j,i,a,meta,b,n in pairs:
        s,t=b['state'],n['state']
        assert s['ticks']==mem.ticks and s['ticks']<task.horizon
        mem.ticks=int(t['ticks'])
        dt=mem.ticks-int(s['ticks'])
        assert 0<dt<=len(expand(a,s,8))*8 and x['mask'][j,MACROS.index(a)]
        assert sha(x['pov'][j])==b['pov_sha256'] and sha(x['pov'][j+1])==n['pov_sha256']
        final=i==m['decisions']-1 and m['reason'] in ('horizon','death','environment')
        tracker.update(t,a,dt,None,final=final)
    if not final: tracker.update(t,'noop',0,None,final=True)
    assert mem.ticks==m['ticks']
    for key in ('milestones','score','success','events','collected'):
        a,b=tracker.summary()[key],m['summary'][key]
        if key in ('events','collected'):
            # Reading a missing Counter/defaultdict key in the live expert can
            # materialize a zero. Compare every key, including unexpected gains.
            assert all(a.get(k,0)==b.get(k,0) for k in set(a)|set(b)),(m['seed'],key)
        else:
            assert a==b,(m['seed'],key)
    assert m['points']=={v.key:[tracker.done.get(v.key),v.points if v.key in tracker.done else 0] for v in task.milestones}

def check(checksums=True):
    if checksums:
        for l in (D/'SHA256SUMS').read_text().splitlines():
            h,p=l.split('  ',1)
            assert digest(D/p)==h,p
    protocol=read(D/'protocol.json')
    for k,h in dict(protocol['sources'],**protocol['frozen_files']).items():
        assert digest(k)==h,k
    split={r['seed']:r['split'] for r in protocol['roster']}
    assert len(split)==24 and not set(split).intersection(protocol['exclusion_superset'])
    roster=list(readlines(Path('runs/demo/phase0_v2/trajectories.jsonl')))
    assert not set(split).intersection(r['seed'] for r in roster)
    split.update({r['seed']:r['split'] for r in roster})
    cond=read(Path('runs/bc/phase1_1_bc/condition_map.json'))['conditions']
    assert len(cond)==39
    receipts=[read(f) for f in (D/'raw').glob('*/receipt.json')]
    if checksums:
        assert len(receipts)<=24 and all(r['closed'] for r in receipts)
    else:
        receipts=[r for r in receipts if r['closed']]
    assert sum(r['decisions'] for r in receipts)<=8000 and sum(r['started_actions'] for r in receipts)<=16
    for r in receipts:
        f=D/'raw'/str(r['seed'])
        assert r['split']==split[r['seed']] and digest(f/'collector.py.txt')==r['collector']
        if r['started_actions']: assert digest(f/'expert.py.txt')==r['teacher']
    ann=readlines(D/'annotations.jsonl')
    side=readlines(D/'decisions.jsonl.gz')
    rows={(r['seed'],r['step']):r for r in side}
    assert len(rows)==len(side)
    assert {(r['seed'],r['step']) for r in ann}=={k for k,r in rows.items() if r['learnability']=='current'}
    sources={}
    checked=0
    for folder in folders():
        m,x,pairs=world(folder)
        seed=m['seed']
        if 'summary' in m:
            replay(m,x,pairs)
            checked+=1
        else:
            assert any(all(m[k]==v for k,v in f.items()) for f in roster if f['trajectory_id']==m['trajectory_id'])
        for j,i,a,meta,b,n in pairs:
            r=rows[seed,i]
            assert r['before']==b['state'] and r['after']==n['state'] and r['executed_action']==a
            assert r['tick_before']==b['state']['ticks'] and r['tick_after']==n['state']['ticks']
            assert r['condition_id']==cond[r['condition']]['id'] and r['condition']==r['skill_id']+'/'+r['phase_id']
            assert r['task']==m['task'] and r['split']==m['split']==split[seed] and r['boundary']==j
            assert r['course_mask']==x['mask'][j].astype(int).tolist() and r['route_mask'] is None
            assert r['student_action'] is r['actual_condition'] is r['intervention'] is None
            assert r['learnability'] in ('current','public_history','privileged_only','invalid')
            assert (r['path'] is not None)==(r['learnability']=='current')
            assert a==MACROS[r['expert_action']] and x['mask'][j,r['expert_action']]
            np.testing.assert_allclose(vectorize(b['state'],TASK_INDEX[m['task']]),x['vec'][j],atol=2e-7)
            assert np.array_equal(action_mask(b['state']),x['mask'][j])
            for k in ('vec','mask','pov'): assert sha(x[k][j])==r[k+'_sha256']
            if r['path']:
                sources[seed,i]=[x[k][j].copy() for k in ('pov','vec','mask')]
                if a=='attack':
                    e=r['evidence']
                    assert e['ray']['hit']=='entity' and e['ray']['type']==r['target_type']
                    assert any(h['id']==e['typed_target']['id'] and h['hp'][1]<h['hp'][0] for h in e['hp_changes'])
                if r['phase_id']=='pickup': assert r['evidence']['meat_window'][1]
                if a=='eat':
                    s,t=r['before'],r['after']
                    assert s['food']<t['food'] and t[s['hand']]<s[s['hand']]
    bykey={(r['path'],r['row']):r for r in ann}
    assert len(bykey)==len(ann)
    files=readlines(D/'manifest.jsonl')
    assert sum(m['rows'] for m in files)==len(ann)
    idx=defaultdict(list)
    unique=set()
    for f in files:
        name=f['path']
        assert digest(name)==f['sha256']
        idx[f['split']+('_mineral' if f['resource_route_required'] else '' if f['additional'] else '_overlap')].append(name)
        with np.load(name,allow_pickle=False) as z:
            validate_npz(z)
            assert len(z['labels'])==f['rows']
            for j,y in enumerate(z['labels']):
                r=bykey.pop((name,j))
                k=r['seed'],r['step']
                assert r==rows[k] and r['expert_action']==y and r['seed']==f['seed'] and r['split']==f['split']
                assert f['additional']==(r['frozen_ref'] is None)
                assert f['resource_route_required']==r['resource_route_required']
                fingerprint=tuple(r[k+'_sha256'] for k in ('pov','vec','mask'))
                assert fingerprint not in unique
                unique.add(fingerprint)
                for key,arr in zip(('pov','vec','mask'),sources.pop(k)):
                    assert np.array_equal(arr,z[key][j])
                if r['frozen_ref']:
                    p,u=r['frozen_ref']
                    with np.load(p,allow_pickle=False) as old:
                        assert all(np.array_equal(old[k][u],z[k][j]) for k in z.files)
    assert not sources and not bykey
    for k in ('train','validation','train_overlap','validation_overlap','train_mineral','validation_mineral'):
        assert (D/(k+'.txt')).read_text().splitlines()==idx[k]
    for item in read(D/'legacy/verified.json'):
        assert digest(D/'legacy'/item['replay'])==item['origin']['replay_sha256']
        assert item['origin'] in roster
    print('verified',checked,'course replays,',len(side),'decisions,',len(ann),'admitted,',
          sum(f['rows'] for f in files if f['additional']),'additional')
def crosscheck():
    ann=readlines(D/'annotations.jsonl')
    keys={(r['pov_sha256'],r['vec_sha256'],r['mask_sha256']):r for r in ann}
    count=0
    for p in Path('runs/demo/phase0_v2/slices').glob('*.npz'):
        with np.load(p,allow_pickle=False) as z:
            for a,b,c,y in zip(z['pov'],z['vec'],z['mask'],z['labels']):
                count+=1
                r=keys.get((sha(a),sha(b),sha(c)))
                if r:
                    assert r['frozen_ref'] and y==r['expert_action'],(p,r['step'])
    assert count==18286
    print('frozen preframes checked',count)
if __name__=='__main__':
    check()
    if '--frozen' in sys.argv: crosscheck()
