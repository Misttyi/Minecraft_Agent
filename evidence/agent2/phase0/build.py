"""Build conservative skill-labelled candidates from immutable real recordings."""
import argparse
import csv
from collections import defaultdict, Counter
import numpy as np
from evidence.agent2.phase0.common import *
from mc_rl.macros import MACROS
from mc_rl.features import MEAT_ITEMS

def candidates():
    old = rows(ROOT/'runs/demo/route3_dagger01_lessons/samples.jsonl')
    for r in old:
        r = dict(r)
        r['replay'] = r['source'] if r['source'].startswith('evidence/') else 'evidence/agent2/replays/'+Path(r['source']).name
        r['origin'] = 'aaad523'
        yield r
    index = rows(REC/'runs/demo/recovery_v4/episodes.jsonl')
    details = rows(REC/'evidence/agent2/recovery_v4/episodes.jsonl')
    for r in index:
        d = next(x for x in details if x.get('file') == r['path'])
        yield dict(path=rel(REC/r['path']), source=rel(REC/d['source']), replay=rel(REC/'evidence/agent2/recovery_v4/replays'/Path(d['source']).name),
                   sha256=r['sha256'], source_sha256=d['source_sha256'], start=d['start'], stop=d['stop'],
                   seed=r['seed'], split=r['split'], task=r['task'], origin='e9efdf0')

    # Only state-verified, uninterrupted intervals enter BC; complete new episodes remain archived.
    from evidence.agent2.phase0.live_events import discover
    events, _ = discover()
    for e in events:
        if e['success'] and e.get('eligible',True):
            yield dict(path=e['source'], source=e['source'], replay=e['replay'], sha256=e['source_sha256'],
                       source_sha256=e['source_sha256'], start=e['start'], stop=e['stop'], seed=e['seed'],
                       split=e['split'], task=e['task'], origin='phase0_live')

def _remembered_drop(a,targets):
    # An arbitrary nearby item (e.g. a sapling) does not establish meat pickup intent.
    # Reproduce the teacher's generic-drop gate only when its prior sighting was recorded.
    sight=a.get('remembered_prey')
    return (sight is not None and 0<=a['ticks']-sight[2]<180 and any(
        e.get('name') in ('item','Item') and math.hypot(e['dx'],e['dz'])<6
        and math.hypot(a['x']+e['dx']-sight[0],a['z']+e['dz']-sight[1])<3
        for e in targets))

def _unstick_intent(t,i,m):
    # Only past and current state plus the chosen corrective action establish intent.
    from evidence.agent2.phase0.recovery_events import ADJUST, MOVE, dist
    if i < 3 or m not in ADJUST or m==t[i]['macro']: return False
    a=t[i-3]
    return all(r['macro'] in MOVE and dist(a,r)<.3 and abs(a['y']-r['y'])<.6
               for r in t[i-2:i+1])

def label(t, i, task):
    """Intent uses the action and its PRE-state; outcomes use the next boundary.

    No future outcome is used to choose a skill. Uncertain attacks/noops are
    excluded; uncertain success stays null. This is a candidate annotation,
    not a claim that every historical teacher action was optimal.
    """
    a,b=t[i:i+2]; m=b['macro']; phase=None
    water_pending=False
    if 'foot' in a and not dry(a):
        for previous in reversed(t[:i+1]):
            if dry(previous): break
            if previous.get('foot')==7:
                water_pending=True;break
    if task=='combat' and b.get('corrective_intent')=='retreat':
        skill,phase='combat','retreat'
    elif task=='combat' and (b.get('corrective_intent')=='engage' or
        m=='attack' and (a.get('ray') or '').startswith(('entity:Zombie@','entity:Spider@','entity:Skeleton@','entity:Creeper@'))):
        skill,phase='combat','engage'
    elif a.get('air',300)<290 or a.get('foot')==7 and a.get('air',300)<300:
        skill,phase='recovery','restore_air'
    elif water_pending:
        skill,phase='recovery','leave_water'
    elif b.get('hunt_pre_intent')=='find':
        skill,phase='hunting','find'
    elif b.get('bank_avoid_action'):
        skill,phase='navigation','avoid'
    elif _unstick_intent(t,i,m):
        skill,phase='recovery','unstick'
    elif m in ('craft_planks','craft_stick'):
        skill,phase='crafting','process_materials'
    elif m=='craft_table': skill,phase='crafting','make_table'
    elif m=='place_table': skill,phase='crafting','place_table'
    elif m in ('craft_pickaxe','craft_sword'): skill,phase='crafting','make_tools'
    elif m in ('craft_torch','place_torch','craft_furnace','place_furnace','smelt_meat'): skill,phase='crafting','make_supplies'
    elif m=='equip_meat': skill,phase='food','equip'
    elif m=='eat': skill,phase='food','consume'
    elif m=='seal_above': skill,phase='shelter','seal'
    elif m=='dig_down' and task in ('shelter','survive_day','nightfall'): skill,phase='shelter','dig'
    elif task=='eat' and a['meat']>0: skill,phase='food','prepare'
    elif m in ('noop','sneak') and a.get('sealed',0)>0 and 12500<=a['ticks']<=23000: skill,phase='survival','hold_night'
    elif m in ('noop','sneak') and a.get('sealed',0)>0: skill,phase='shelter','verify'
    elif task=='shelter' or task in ('survive_day','nightfall') and a['ticks']>=10800:
        if m=='noop': return None
        skill,phase='shelter', 'dig' if a.get('shaft') is not None and a['shaft']>0 else 'site'
    elif task in ('hunt','eat') and a['hand']=='wooden_sword' and b.get('missing_id') and b.get('search_phase') in ('return_to_sighting','sweep_last_sighting'):
        # v4 writes this teacher decision metadata to the resulting boundary. It
        # was set by act() on the pre-observation; no future outcome chooses intent.
        skill,phase='hunting','track'
    elif m=='chop' or m=='dig_down': skill,phase='gathering','harvest'
    elif task in ('hunt','eat') and a['wooden_sword']>0:
        skill='hunting'
        targets=a.get('targets',[])
        if m=='attack':
            if not (a.get('ray') or '').startswith(('entity:Cow@','entity:Pig@')): return None
            phase='strike'
        elif any(e.get('name') in ('beef','porkchop') for e in targets) or _remembered_drop(a,targets): phase='pickup'
        elif b.get('search_phase') in ('return_to_sighting','sweep_last_sighting'): phase='track'
        elif a.get('nearest_animal') is not None: phase='approach' if m in ('forward','forward_jump','sprint_jump') else 'track'
        else: phase='find'
    elif task=='tools' and a.get('table_pos') and not a.get('table_near') and a['planks']>=2 and a['stick']>=1:
        skill,phase='crafting','return_table'
    elif m=='attack': return None
    elif m=='noop': return None
    elif a.get('items') and a.get('nearest_log') is not None:
        skill,phase='gathering','pickup'
    else:
        skill,phase='navigation', 'approach' if a.get('nearest_log') is not None and a['nearest_log']<=12 else 'search'
    evidence=[f'trace:{i}->{i+1}', f'intent_rule:{skill}/{phase}', 'clock:TaskEnv_measured_ticks']
    progress=success=failure=None
    delta={k:b[k]-a[k] for k in ('log','planks','stick','crafting_table','wooden_sword','wooden_pickaxe','meat','food','air','dirt','cobblestone','coal','torch') if k in a and k in b and b[k]!=a[k]}
    evidence += [f'delta:{k}:{v:g}' for k,v in delta.items()]
    event=[]
    product={'craft_planks':'planks','craft_stick':'stick','craft_table':'crafting_table','craft_sword':'wooden_sword','craft_pickaxe':'wooden_pickaxe','craft_torch':'torch'}
    if m in product and gained(a,b,product[m]): progress=success=True;event.append('crafted_'+product[m])
    if m=='place_table' and delta.get('crafting_table',0)<0:
        # Inventory alone is an event candidate; visual/map confirmation is separate.
        progress=True;event.append('table_inventory_decrease')
    if skill=='gathering' and any(delta.get(k,0)>0 for k in ('log','coal','cobblestone')):
        progress=True; event.append('resource_pickup')
    if skill=='combat' and phase=='retreat':
        from evidence.agent2.phase0.live_events import contacts,entity,hd
        before=entity(a,b.get('threat_id'));after=entity(b,b.get('threat_id'))
        if before and after and hd(b,after)>hd(a,before)+.5 and b['life']>=a['life']:
            progress=True;event.append('hostile_distance_grew')
        start=i
        while start and t[start].get('corrective_intent')=='retreat' and t[start].get('threat_id')==b.get('threat_id'):
            start-=1
        if any(q['chain']=='combat_retreat' and q['success'] and q['stop']==i+1-start
               for q in contacts(t[start:i+2])):
            progress=success=True;event.append('verified_short_retreat')
    if skill=='combat' and phase=='engage':
        from evidence.agent2.phase0.live_events import hit as hostile_hit
        if hostile_hit(a,b): progress=True;event.append('hostile_hit')
    if phase=='unstick' and math.hypot(b['x']-a['x'],b['z']-a['z'])>=1.5:
        progress=True;event.append('movement_restored')
    if hit(a,b): progress=True;event.append('prey_hit')
    if delta.get('meat',0)>0: progress=True;event.append('meat_pickup')
    if m=='equip_meat' and b['hand'] in MEAT_ITEMS and b['meat']>0: progress=success=True;event.append('meat_equipped')
    if m=='eat' and a['hand'] in MEAT_ITEMS and delta.get('meat',0)<0 and delta.get('food',0)>0:
        progress=success=True;event.append('actual_meal')
    if a.get('air',300)<300 and b.get('air',0)>a.get('air',300):
        event.append('air_recovered'); progress=True
        if phase=='restore_air' and b['air']==300: success=True
    if water_pending and dry(b): progress=success=True;event.append('left_water')
    if m=='seal_above' and (delta.get('dirt',0)<0 or delta.get('cobblestone',0)<0) and a.get('overhead',[0])[0]==1 and b.get('overhead',[1])[0] not in (0,1,7,8):
        progress=success=True; event.append('actual_seal')
    if phase=='hold_night' and a['life']==b['life'] and b.get('sealed',0)>0:
        event.append('night_safe_interval')
    evidence += ['event:'+e for e in event]
    return dict(skill_id=skill,phase_id=phase,progress=progress,success=success,failure=failure,evidence=evidence)

def build(root):
    root.mkdir(parents=True, exist_ok=True); (root/'slices').mkdir(exist_ok=True)
    rejected=[]; trajectories={}; selected=defaultdict(set); metadata={}; trace_cache={}
    forbidden_seeds=forbidden(); split_by_seed={}
    for c in candidates():
        if c['seed'] in forbidden_seeds:
            rejected.append(dict(path=c['path'],seed=c['seed'],reason=forbidden_seeds[c['seed']])); continue
        if split_by_seed.setdefault(c['seed'],c['split']) != c['split']: raise ValueError('split conflict')
        src=ROOT/c['source']; rp=ROOT/c['replay']
        if not src.exists() or not rp.exists():
            rejected.append(dict(path=c['path'],reason='missing_original_or_replay'));continue
        if sha(ROOT/c['path']) != c['sha256']: raise ValueError('historical selection SHA mismatch: '+c['path'])
        digest=sha(src)
        if c.get('source_sha256') and digest!=c['source_sha256']: raise ValueError('source SHA mismatch')
        key=(c['seed'],c['task'],digest)
        if key not in trace_cache: trace_cache[key]=replay(rp)
        t,frames,m=trace_cache[key]; data=arrays(src); n=len(data['labels'])
        a,b=c['start'],c['stop']
        if c['origin'] != 'phase0_live':
            assert all(np.array_equal(arrays(ROOT/c['path'])[k], data[k][a:b]) for k in KEYS)
        assert len(t)==len(frames)==n+1 and frames.dtype==np.uint8
        assert np.array_equal(data['pov'],frames[:-1])
        assert [MACROS[int(x)] for x in data['labels']]==[r['macro'] for r in t[1:]]
        assert np.all(np.diff([r['ticks'] for r in t])>0)
        setup=m.get('setup',[])
        if isinstance(setup,dict): raise ValueError('unknown setup format')
        setup=sorted(set(setup)|{j-1 for j,r in enumerate(t) if j and r.get('lesson_stage')=='setup_departure'})
        tid=f"minerl:{c['seed']}/{c['task']}/{digest}"
        trajectories[key]=dict(schema_version=SCHEMA,world_id=f"minerl:{c['seed']}",seed=c['seed'],trajectory_id=tid,
            task=c['task'],source_path=c['source'],source_sha256=digest,replay_path=c['replay'],replay_sha256=sha(rp),
            source_decisions=n,split=c['split'],collector_revision=m.get('episode',{}).get('collector_sha256'),teacher_sha256=m.get('teacher_sha256',m.get('episode',{}).get('teacher_sha256')),
            setup_ranges=runs(setup), provenance_commit=c['origin'])
        metadata[key]=c
        selected[key].update(set(range(a,b))-set(setup))
    windows=[]; annotations=[]; stage_counts=defaultdict(lambda:dict(rows=0,worlds=set(),events=0,windows=set()))
    for key,inds in selected.items():
        tr=trajectories[key]; t,frames,m=trace_cache[key]; src=arrays(ROOT/tr['source_path'])
        labels={i:label(t,i,tr['task']) for i in sorted(inds)}
        for i,v in labels.items():
            if v is None: rejected.append(dict(source=tr['source_path'],step=i,reason='intent_unconfirmed'))
        for a,b in runs(i for i in inds if labels[i] is not None):
            path=root/'slices'/f"{tr['task']}_{tr['seed']}_{tr['source_sha256'][:12]}_{a}_{b}.npz"
            np.savez_compressed(path,**{k:v[a:b] for k,v in src.items()})
            w=dict(schema_version=SCHEMA,path=rel(path),sha256=sha(path),trajectory_id=tr['trajectory_id'],split=tr['split'],start=a,stop=b)
            windows.append(w)
            for row,i in enumerate(range(a,b)):
                ann=dict(schema_version=SCHEMA,path=rel(path),row=row,world_id=tr['world_id'],trajectory_id=tr['trajectory_id'],step=i,
                    tick_before=int(t[i]['ticks']),tick_after=int(t[i+1]['ticks']),expert_action=int(src['labels'][i]),**labels[i])
                annotations.append(ann)
                counts=stage_counts[(tr['split'],ann['skill_id'],ann['phase_id'])]
                counts['rows']+=1;counts['worlds'].add(tr['world_id']);counts['windows'].add(rel(path));counts['events']+=sum(e.startswith('event:') for e in ann['evidence'])
    active={w['trajectory_id'] for w in windows}
    published=[tr for tr in trajectories.values() if tr['trajectory_id'] in active]
    from evidence.agent2.phase0.live_events import discover
    _, live_episodes=discover()
    for ep in live_episodes:
        world='minerl:'+str(ep['seed'])
        tid=f"{world}/{ep['task']}/{ep['source_sha256']}"
        if tid in active: continue
        trace,_,m=replay(ROOT/ep['replay'])
        published.append(dict(schema_version=SCHEMA,world_id=world,seed=ep['seed'],trajectory_id=tid,task=ep['task'],
            source_path=ep['source'],source_sha256=ep['source_sha256'],replay_path=ep['replay'],replay_sha256=ep['replay_sha256'],
            source_decisions=ep['decisions'],split='diagnostic',allocated_split=ep['split'],
            collector_revision=m['episode']['collector_sha256'],teacher_sha256=m['episode']['teacher_sha256'],
            setup_ranges=runs(i-1 for i,r in enumerate(trace) if i and r.get('lesson_stage')=='setup_departure'),
            provenance_commit='phase0_live',exclusion='no_selected_verified_target_interval'))
    write(root/'trajectories.jsonl',published)
    write(root/'windows.jsonl',windows);write(root/'annotations.jsonl',annotations)
    write(HERE/'excluded.jsonl',rejected)
    for split in ('train','validation'):
        (root/(split+'.txt')).write_text(''.join(w['path']+'\n' for w in windows if w['split']==split),encoding='utf-8')
    with (HERE/'coverage.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['split','skill_id','phase_id','actions','windows','worlds','event_records','status']);writer.writeheader()
        for split in ('train','validation'):
            for skill,phases in VOCAB.items():
                for phase in phases.split():
                    c=stage_counts[(split,skill,phase)]
                    writer.writerow(dict(split=split,skill_id=skill,phase_id=phase,actions=c['rows'],windows=len(c['windows']),worlds=len(c['worlds']),event_records=c['events'],status='candidate_pending_semantic_review' if c['rows'] else 'gap'))
    summary=dict(schema_version=SCHEMA,status='blocked',reason='Agent 3 cross-signoff pending; see handoff and current coverage tables.',
        excluded_worlds=forbidden_seeds, counts={s:dict(files=sum(w['split']==s for w in windows),actions=sum(w['stop']-w['start'] for w in windows if w['split']==s),worlds=len({tr['world_id'] for tr in trajectories.values() if tr['split']==s and tr['trajectory_id'] in active})) for s in ('train','validation')})
    write(root/'summary.json',[summary]); print(summary['counts'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='runs/demo/phase0_v1');args=p.parse_args();build(ROOT/args.root)
