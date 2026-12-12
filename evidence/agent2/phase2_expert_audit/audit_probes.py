"""Offline source-dependency witnesses. Never imports/starts MineRL.

Synthetic witnesses prove dependence, NOT real-world effectiveness.
Run from the checkout with python -B -m evidence.agent2.phase2_expert_audit.audit_probes.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
from mc_rl.features import EpisodeMemory, snapshot, vectorize
from mc_rl.tasks import get_task
from mc_rl.macros import MACRO_INDEX, action_mask
from mc_rl import privileged as P
from evidence.agent2.phase0_v2_supplement.controller import SupplementTeacher, Expert

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

def teacher():
    t = SupplementTeacher(0)
    t.reset(get_task('survive_day'))
    t.mem = SimpleNamespace(ticks=0, spawn=(0.,64.,0.), last_macro='noop')
    return t

def run():
    s = snapshot({})
    s.update(x=0., y=64., z=0., yaw=0., pitch=0., ticks=0., stuck=0.)
    public = np.zeros((64,64,3),np.uint8).tobytes()+vectorize(s,0).tobytes()+action_mask(s).tobytes()+b'goal:gathering'
    public_sha=hashlib.sha256(public).hexdigest()
    cases=[]
    def pair(name,left,right,expected_distinct=True):
        a,b=left(),right()
        assert (a!=b)==expected_distinct,(name,a,b)
        assert a in MACRO_INDEX and b in MACRO_INDEX
        cases.append(dict(id=name,kind='synthetic_same_public_input_dependency',public_sha256=public_sha,
                          left_action=a,right_action=b,different=a!=b,
                          legal=bool(action_mask(s)[MACRO_INDEX[a]] and action_mask(s)[MACRO_INDEX[b]])))
    pair('hidden_log_side',lambda:teacher().chop_toward(s,dict(logs=[(-4,1.5,4)])),
         lambda:teacher().chop_toward(s,dict(logs=[(4,1.5,4)])))
    def memory_action(field):
        t=teacher(); p=dict(logs=[(0,1.5,5)]); key=t._key(s,p['logs'][0])
        if field=='attempts':t.attempts[key]=30
        if field=='no_progress':t.target=key;t.best_dist=5;t.no_progress=24
        return t.chop_toward(s,p)
    for name in ['attempts','no_progress']:
        pair('memory_'+name,lambda:memory_action(None),lambda name=name:memory_action(name))
    def blacklisted(flag):
        t=teacher();p=dict(logs=[(4,1.5,4)])
        if flag:t.blacklist.add(t._key(s,p['logs'][0]))
        return t.chop_toward(s,p)
    pair('memory_blacklist',lambda:blacklisted(False),lambda:blacklisted(True))
    def chop_count(n):
        t=teacher();p=dict(logs=[],ray=dict(hit='block',type='log',distance=2))
        # Exact aimed key is obtained from the unmodified controller's first call.
        t.chop_toward(s,p);t.chops=n
        return t.chop_toward(s,p)
    pair('memory_chops',lambda:chop_count(0),lambda:chop_count(10))
    def enemy(dx):
        t=teacher();tracker=SimpleNamespace(collected=defaultdict(float),events={})
        return t.act(s,dict(entities=[dict(name='Zombie',dx=dx,dy=0,dz=0)]),t.mem,tracker)
    pair('hidden_enemy_side',lambda:enemy(-4),lambda:enemy(4))
    def wander(n):
        t=teacher();t.wander_steps=n
        return t.chop_toward(s,dict(logs=[]))
    pair('memory_wander_cadence',lambda:wander(0),lambda:wander(149))
    # Execute the actual EntityTable.from_hero AST without importing MineRL.
    src=(ROOT/'mc_rl/privileged.py').read_text(encoding='utf8')
    tree=ast.parse(src)
    cls=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='EntityTable')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='from_hero')
    mod=ast.Module(body=[method],type_ignores=[]);ns=vars(P).copy()
    exec(compile(ast.fix_missing_locations(mod),'mc_rl/privileged.py:EntityTable.from_hero','exec'),ns)
    table=ns['from_hero'](None,dict(xpos=0,ypos=64,zpos=0,priv_entities=[
        dict(name='item',type='log',quantity=1,x=2,y=64,z=0),
        dict(name='item',type='beef',quantity=1,x=4,y=64,z=0)]))
    priv=P.extract(dict(priv_grid=np.ones(P.GRID_CELLS),priv_entities=table))
    assert table[0,0]==11 and priv['entities'][0]['name']=='item'
    assert priv['nearest_drop']==4
    log_only=P.summarize_privileged(dict(entities=[dict(name='item',dx=2,dy=0,dz=0)]))
    assert log_only['nearest_drop'] is None
    cases.append(dict(id='raw_log_drop_identity_loss',kind='actual_handler_offline_fixture',
        input_type='log',encoded_code=int(table[0,0]),decoded_name=priv['entities'][0]['name'],
        log_only_nearest_drop=log_only['nearest_drop'],mixed_nearest_drop=priv['nearest_drop']))
    # The same public state can disable a known hazard because of hidden cooldown.
    from mc_rl.privileged import grid_index
    grid=np.ones(P.GRID_CELLS,dtype=int)
    for x in range(-10,11):
        for z in range(-10,11):grid[grid_index(x,-1,z)]=4
    grid[grid_index(0,-1,1)]=7
    t=teacher();a=t._hazard_ahead(s,dict(grid=grid));t=teacher();t.hazard_cooldown=2;b=t._hazard_ahead(s,dict(grid=grid))
    assert a is True and b is False
    cases.append(dict(id='hazard_cooldown',kind='synthetic_same_public_input_dependency',
                      hazard_without_cooldown=a,hazard_with_cooldown=b))
    paths=['evidence/agent2/phase0_v2_supplement/controller.py','mc_rl/privileged.py','mc_rl/features.py',
           'evidence/agent2/phase2_expert_audit/inputs/e13a777/mc_rl/phase2_dagger/teacher.py',
           'evidence/agent2/phase2_expert_audit/inputs/e13a777/mc_rl/phase2_dagger/collector.py']
    anchors=[]
    for p in paths:
        for n in ast.walk(ast.parse((ROOT/p).read_text(encoding='utf8'))):
            if isinstance(n,(ast.FunctionDef,ast.ClassDef)):
                anchors.append(dict(path=p,name=n.name,line=n.lineno,end_line=n.end_lineno))
    result=dict(status='passed',real_starts=0,cases=cases,source_anchors=anchors,
                limitation='Dependency witnesses, not real closed-loop or causal action-effect validation.')
    (HERE/'stage1_probes.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status='passed',cases=len(cases),real_starts=0)))

if __name__=='__main__':run()
