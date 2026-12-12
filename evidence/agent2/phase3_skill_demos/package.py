"""Build supervised slices and separate rejection evidence. No training imports."""
import gzip, json, math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from mc_rl.macros import MACROS
from mc_rl.features import MEAT_ITEMS
from mc_rl.privileged import ANIMALS,MEAT_DROPS
from .collect import encode,store
from .data import read,readlines,world,folders,sha
from .decisions import VISUAL,RECIPES,HISTORY,BLOCKS
from .expert import targets,block_at,aimed_block,MEAT
from .register import D,digest
from .review import sheet

ROOT=Path('evidence/agent2/phase3_skill_demos')
C=read(Path('runs/bc/phase1_1_bc/condition_map.json'))['conditions']
FROZEN={(r['trajectory_id'],r['step']):r for r in readlines(Path('runs/demo/phase0_v2/annotations.jsonl'))}
def lookup(seed,i):
    return next((k for k,v in VISUAL.get(seed,{}).items() if i in v),None)

def evidence(m,arrays,pair,seen):
    j,i,a,meta,b,n=pair
    seed=m['seed']
    s,t=b['state'],n['state']
    p=dict(grid=arrays['grid'][j],ray=b['ray'])
    ray=b['ray'] or {}
    tag=meta['intent']
    cell=aimed_block(s,p)
    code=block_at(arrays['grid'][j+1].reshape(9,21,21),t,cell) if cell else None
    visible=list(targets(s,p,b['packet'],ANIMALS+MEAT_DROPS+('coal','log','log2')))
    prefix=lookup(seed,i)
    target=next((e for e in visible if prefix and e['id'].startswith(prefix)),None)
    if prefix: assert target,(seed,i,visible)
    delta={k:t[k]-s[k] for k in ('life','food','log','planks','stick','crafting_table','wooden_pickaxe',
           'wooden_sword','cobblestone','coal','torch','meat')+tuple(MEAT_ITEMS) if t[k]!=s[k]}
    event=dict(delta=delta,ray=ray,cell=cell,block_after=code,hand=[s['hand'],t['hand']],
               typed_target=target,visible_geometry=visible,torch_cells=n['packet'].get('torches'))
    decision=dict(skill_id='navigation',phase_id='search',resource=None,intent=tag,target_type=None,
                  target_visible=False,learnability='privileged_only',reason='no reviewed single-frame choice')
    def label(skill,phase,resource,why,grade='current',kind=None):
        decision.update(skill_id=skill,phase_id=phase,resource=resource,reason=why,learnability=grade,
                        target_type=kind,target_visible=grade=='current' and kind is not None)
    if a=='attack':
        # Recording may include an unreviewed attack. Keep physical evidence even if excluded.
        hits=[]
        for e in b['packet']['entities']:
            if e['name'] not in ANIMALS: continue
            for f in n['packet']['entities']:
                if f['id']==e['id'] and f.get('life',100)>-1 and f.get('life',100)<e.get('life',0):
                    hits.append(dict(id=e['id'],name=e['name'],hp=[e['life'],f['life']]))
        event['hp_changes']=hits
        label('hunting','strike','animal','miss or unverified identity','invalid')
    if target:
        k=target['name']
        if a=='attack':
            assert ray.get('type')==k and ray['hit']=='entity' and ray['distance']<=3.01
            assert any(h['id']==target['id'] for h in hits)
            label('hunting','strike','animal','center ray and same UUID health loss',kind=k)
        elif k in MEAT_DROPS:
            label('hunting','pickup','meat_drop','visible typed drop; follow inventory window',kind=k)
        elif a.startswith(('look','turn')):
            label('hunting','track','animal','visible body offset from crosshair',kind=k)
        else:
            label('hunting','approach','animal','visible prey ahead; close distance',kind=k)
    elif (seed,i) in HISTORY:
        label('hunting','pickup','meat_drop',HISTORY[seed,i],'public_history')
    elif a in RECIPES:
        phase,item=RECIPES[a]
        if a=='craft_stick' and s['coal'] and not s['stick']:
            seen.discard(a)
            decision['intent']='replenish_after_coal'
        ok=delta.get(item,0)*(-1 if a.startswith('place') else 1)>0
        label('crafting',phase,item,'inventory and legal macro' if ok else 'no inventory effect',
              'current' if ok and a not in seen else 'public_history' if ok else 'invalid')
        if ok: seen.add(a)
    elif a in ('equip_sword','equip_pickaxe'):
        item='wooden_'+a[6:]
        ok=t['hand']==item
        label('crafting','make_tools',item,'inventory to main hand','current' if ok and a not in seen else 'invalid')
        seen.add(a)
    elif a in ('equip_meat','eat'):
        k=s['hand'] if a=='eat' else t['hand']
        strong=k in MEAT_ITEMS and (a=='equip_meat' and t[k]>0 or a=='eat' and t[k]<s[k] and t['food']>s['food'])
        label('food','consume' if a=='eat' else 'equip',k,'main hand and species delta' if strong else 'no strong meal',
              'current' if strong and s['food']<20 else 'invalid')
    elif tag=='retain_full':
        label('food','prepare','meat','retain while full, movement depends on terrain history','public_history')
    elif tag in ('track','approach','lost','inspect_ground','scan','relocate','pickup'):
        phase=dict(lost='track',inspect_ground='pickup',scan='find',relocate='find').get(tag,tag)
        label('hunting',phase,'animal' if phase!='pickup' else 'meat_drop','requires previous sighting or route',
              'public_history' if tag in ('scan','lost','inspect_ground') else 'privileged_only')
    elif tag in ('align_ore','survey','check_drop','coal_drop','seek_daylight','check_floor','tunnel','sample_layer','mine_coal') or a=='chop':
        kind=ray.get('type') if ray.get('hit')=='block' else None
        resource='coal_drop' if tag=='coal_drop' else 'coal_ore' if tag=='align_ore' else kind
        label('gathering' if a in ('chop','dig_down') or tag=='coal_drop' else 'navigation',
              'pickup' if tag=='coal_drop' else 'harvest' if a in ('chop','dig_down') else 'approach' if tag=='align_ore' else 'search',
              resource,'dark, ambiguous or route dependent; ray alone insufficient','privileged_only',kind)
        if tag=='align_ore' and (seed,i)==(96241723,364):
            assert a=='turn_right' and meta['target']['u']>48
            label('gathering','locate','coal_ore','dark flecks on right wall; turn toward exposed seam',kind='coal_ore')
            event['face']=meta['target']
        if tag=='coal_drop':
            label('gathering','pickup','coal_drop','typed coal, small against seam; needs recent mining history','public_history','coal')
            event['drop']=meta['target']
        if (seed,i) in BLOCKS:
            assert kind==BLOCKS[seed,i] and a=='chop' and cell
            label('gathering','harvest',kind,'reviewed surface at crosshair',kind=kind)
    elif tag=='air':
        label('recovery','restore_air',None,'unknown shoreline','privileged_only')
    elif tag=='retreat':
        label('combat','retreat',None,'not reviewed','privileged_only')
    if prefix:
        decision['intent']=decision['phase_id']
    elif tag=='archive':
        decision['intent']=a if decision['learnability']=='current' else 'unreviewed_context'
    if tag in ('avoid_edge','hard_block','reserve_pick'):
        decision['intent']=tag
    if tag=='avoid_edge': decision['phase_id']='avoid'
    if tag in ('mine_coal','hard_block') or (a=='chop' and cell):
        event['raw_block']=(b['packet'].get('los') or {}).get('type')
    if target:
        event['distance_after_to_pre_target']=math.hypot(t['x']-target['xyz'][0],t['z']-target['xyz'][2])
        event['tracked_after']=next((e for e in n['packet']['entities'] if e['id']==target['id']),None)
    condition=decision['skill_id']+'/'+decision['phase_id']
    ident=m.get('trajectory_id','minerl:%s/%s/phase3'%(seed,m['task']))
    frozen=FROZEN.get((ident,i))
    if frozen:
        assert frozen['expert_action']==MACROS.index(a)
    return dict(decision,world_id='minerl:'+str(seed),seed=seed,trajectory_id=ident,split=m['split'],task=m['task'],
        step=i,tick_before=int(s['ticks']),tick_after=int(t['ticks']),condition=condition,condition_id=C[condition]['id'],
        expert_action=MACROS.index(a),executed_action=a,execution_source='expert',controlled=False,
        student_action=None,actual_condition=None,route_mask=None,intervention=None,
        course_mask=arrays['mask'][j].astype(int).tolist(),pov_sha256=sha(arrays['pov'][j]),
        vec_sha256=sha(arrays['vec'][j]),mask_sha256=sha(arrays['mask'][j]),
        source='archive_v2' if 'trajectory_id' in m else 'new',boundary=j,
        frozen_ref=[frozen['path'],frozen['row']] if frozen else None,
        before=s,after=t,evidence=event,path=None,row=None)


def assess(rows):
    for pos,r in enumerate(rows):
        a=r['executed_action']
        event=r['evidence']
        target=event['typed_target']
        step=r['step']
        future=[q for q in rows[pos:pos+16] if q['step']-step<=15]
        if target:
            k=target['name']
            meat=MEAT.get(k,k)
            gains=[q['step'] for q in future if q['evidence']['delta'].get(meat,0)>0]
            event['meat_window']=[meat,gains]
            if r['phase_id']=='pickup' and not gains:
                r.update(learnability='invalid',reason='no matching gain within 16 macros')
        if target and r['phase_id']=='approach':
            ok=event['distance_after_to_pre_target']<target['d']-.1
            assert ok,(r['seed'],r['step'])
        elif target and r['phase_id']=='track':
            key='yaw' if a.startswith('turn') else 'pitch'
            gap=lambda state:abs((target[key]-state[key]+180)%360-180)
            event['aim_error']=[gap(r['before']),gap(r['after'])]
            ok=event['aim_error'][1]<event['aim_error'][0]
            if not ok:r.update(learnability='invalid',reason='no angular improvement toward observed target')
        elif a in ('attack','chop','dig_down'):
            ok=bool(event.get('hp_changes')) if a=='attack' else bool(event['cell'] and event['block_after']==1)
        elif r['learnability']=='current':
            ok=True
        else:
            ok=None
        r.update(success=ok,failure=r['reason'] if ok is False or r['learnability']!='current' else None)
        if a=='attack' and ok is False:
            r['failure']='unconfirmed damage'
        if a in ('chop','dig_down') and ok is False:
            r['failure']='no confirmed aimed-cell removal'
        if r['phase_id']=='pickup' and target:
            r['success']=bool(event['meat_window'][1])
        r['next_meat_or_coal']=[q['step'] for q in future if any(q['evidence']['delta'].get(k,0)>0 for k in ('meat','coal'))]
        r['end_of_window']=future[-1]['step']
        r['resource_route_required']=r['task']=='torch' and r['skill_id'] in ('navigation','gathering') and r['resource']!='log'

def build():
    data=D/'data'
    data.mkdir(exist_ok=True)
    groups=[]
    choices=defaultdict(set)
    for f in folders():
        m,x,pairs=world(f)
        seen=set()
        rows=[evidence(m,x,pair,seen) for pair in pairs]
        assess(rows)
        for r in rows:
            r['evidence_ref']=f.relative_to(D).as_posix()
            if r['learnability']=='current':
                choices[(r['pov_sha256'],r['vec_sha256'],r['mask_sha256'])].add(r['expert_action'])
        groups.append((f,m,rows))
    annotations=[]
    manifest=[]
    side=[]
    indices=defaultdict(list)
    used=set()
    for folder,m,rows in groups:
        selected=[]
        for r in rows:
            key=(r['pov_sha256'],r['vec_sha256'],r['mask_sha256'])
            if r['learnability']=='current':
                if len(choices[key])>1 or key in used:
                    r.update(learnability='invalid',reason='duplicate or conflict',failure='duplicate or conflict')
                else:
                    used.add(key)
                    selected.append(r)
            side.append(r)
        if not selected:continue
        _,x,_=world(folder)
        images=[]
        for novel,route in ((True,False),(True,True),(False,False)):
            chunk=[r for r in selected if (r['frozen_ref'] is None)==novel and r['resource_route_required']==route]
            if not chunk:continue
            stem=str(m['seed'])+('_mineral' if route else '_additional' if novel else '_overlap')
            file=data/(stem+'.npz')
            ids=[r['boundary'] for r in chunk]
            arrays={k:x[k][ids] for k in ('pov','vec','mask')}
            labels=np.array([r['expert_action'] for r in chunk],dtype=np.int64)
            assert arrays['mask'][np.arange(len(ids)),labels].all()
            np.savez_compressed(file,labels=labels,**arrays)
            name=(ROOT/'data'/file.name).as_posix()
            for row,r in enumerate(chunk):
                r.update(path=name,row=row)
                annotations.append(r)
                images.append((arrays['pov'][row],str(r['step'])+' '+r['executed_action']))
            split=m['split']
            indices[split+'_mineral' if route else split if novel else split+'_overlap'].append(name)
            manifest.append(dict(seed=m['seed'],world_id=chunk[0]['world_id'],split=split,task=m['task'],path=name,
                                 rows=len(ids),sha256=digest(file),additional=novel,resource_route_required=route,source=chunk[0]['source']))
        sheet(images,data/(str(m['seed'])+'.png'),min(len(images),8))
    for k in ('train','validation','train_overlap','validation_overlap','train_mineral','validation_mineral'):
        (D/(k+'.txt')).write_bytes(''.join(n+'\n' for n in indices[k]).encode())
    for name,items in [('annotations',annotations),('manifest',manifest)]:
        (D/(name+'.jsonl')).write_bytes(''.join(encode(r)+'\n' for r in items).encode())
    with gzip.open(D/'decisions.jsonl.gz','wt',encoding='utf8') as f:
        for r in side: f.write(encode(r)+'\n')
    print('sidecar',len(side),Counter(r['learnability'] for r in side))
    for split in ('train','validation'):
        for novel in (True,False):
            x=[r for r in annotations if r['split']==split and (r['frozen_ref'] is None)==novel]
            print(split,'additional' if novel else 'overlap',len(x),Counter(r['condition'] for r in x))
if __name__=='__main__':
    build()
