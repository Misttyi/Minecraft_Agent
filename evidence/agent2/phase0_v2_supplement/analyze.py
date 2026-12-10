"""Conservative, replay-addressable factual events and candidates. Never modifies raw recordings."""
import csv,json,math
import numpy as np
from collections import defaultdict
from pathlib import Path
from .record import ROOT,H,OUT,digest
from .live_io import write_json
from mc_rl.features import MEAT_ITEMS
from mc_rl.privileged import ANIMALS,MEAT_DROPS,grid_index
from mc_rl.tasks import SUNSET_TICK,NIGHT_TICK

SPECIES=dict(zip(ANIMALS,MEAT_DROPS))
def dump_rows(p,rows):p.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows),encoding='utf8')
def rel(p):return p.relative_to(ROOT).as_posix()
def read(p):return json.loads(p.read_text(encoding='utf8'))

def tick_exposure(before,after):
    if not 0<=before<=after:raise ValueError('invalid measured tick interval')
    return {name:max(0,min(after,hi)-max(before,lo)) for name,lo,hi in (
        ('before9000',0,9000),('9000_to_dusk',9000,SUNSET_TICK),
        ('dusk',SUNSET_TICK,NIGHT_TICK),('night',NIGHT_TICK,float('inf')))}
def bodies(t):
    return {str(e['id']):e for e in t.get('diagnostic',{}).get('packet',{}).get('entities',[])
            if e.get('id') and e.get('name') in ANIMALS and e.get('life') is not None}
def hit_identity(pre,post):
    ray=pre.get('diagnostic',{}).get('priv',{}).get('ray') or {}
    if ray.get('hit')!='entity' or ray.get('type') not in ANIMALS or ray.get('distance',100)>3.2:return None
    before,after=bodies(pre),bodies(post);s=pre['state'];yaw=math.radians(s['yaw']);pitch=math.radians(s['pitch']);d=ray['distance']
    px=s['x']-math.sin(yaw)*math.cos(pitch)*d;pz=s['z']+math.cos(yaw)*math.cos(pitch)*d
    py=s['y']+1.62-math.sin(pitch)*d
    heights=dict(Cow=1.4,Pig=.9,Sheep=1.3,Chicken=.7,Rabbit=.5)
    candidates=[k for k,e in before.items() if e['name']==ray['type'] and all(v in e for v in ('x','y','z'))
                and abs(e['x']-px)<.75 and abs(e['z']-pz)<.75 and e['y']-.3<=py<=e['y']+heights[e['name']]+.2]
    if len(candidates)!=1:return None
    k=candidates[0]
    if k in after and after[k]['name']==before[k]['name'] and after[k]['life']<before[k]['life']:
        return dict(entity_id=k,species=before[k]['name'],before_life=before[k]['life'],after_life=after[k]['life'])
    return None

def factual_events(m):
    events=[];tr=m['trace'];shaft_reference=None
    for i,a in enumerate(m['actions']):
        pre,post=tr[i],tr[i+1];s,t=pre['state'],post['state'];action=a['macro']
        common=dict(step=i,tick_before=pre['ticks'],tick_after=post['ticks'],macro=action)
        def emit(kind,**data):events.append(dict(common,event=kind,**data))
        present={e.get('name') for e in pre.get('diagnostic',{}).get('priv',{}).get('entities',[]) if e.get('name') in ANIMALS}
        for species in present:emit('teacher_entity_presence',species=species,visual_confirmed=False)
        if a.get('skill_id')=='hunting' and a.get('phase_id')=='pickup':
            drops={e.get('name') for e in pre.get('diagnostic',{}).get('priv',{}).get('entities',[])}
            for species,meat in SPECIES.items():
                if meat in drops:emit('independent_pickup_label',species=species,meat=meat,basis='teacher_drop_type_not_inventory_gain')
        ray=pre.get('diagnostic',{}).get('priv',{}).get('ray') or {}
        if ray.get('hit')=='entity' and ray.get('type') in ANIMALS:
            emit('aim',species=ray['type'],distance=ray.get('distance'),basis='teacher_ray_not_visual_confirmation')
            if action=='attack' and ray.get('distance',100)<=3.2:emit('contact_attempt',species=ray['type'])
        if action=='attack':
            hit=hit_identity(pre,post)
            if hit:emit('confirmed_hit',**hit)
        for species,meat in SPECIES.items():
            if t[meat]>s[meat] and action!='smelt_meat':emit('pickup',species=species,meat=meat,quantity=t[meat]-s[meat])
        hand=t['hand']
        if action=='equip_meat' and hand in MEAT_ITEMS and s[hand]>0 and hand!=s['hand']:
            emit('equip_meat',meat=hand,before_hand=s['hand'],after_hand=hand)
        if action=='eat' and s['hand'] in MEAT_ITEMS:
            meat=s['hand']
            if t[meat]<s[meat] and t['food']>s['food']:
                emit('actual_meal',meat=meat,inventory_delta=t[meat]-s[meat],food_before=s['food'],food_after=t['food'])
        if s['food']==20 and s['hand'] in MEAT_ITEMS:emit('full_food_control',meat=s['hand'],food_after=t['food'])
        if s['food']<=5 and (i==0 or tr[i-1]['state']['food']>5):
            emit('urgent_food_trigger',food=s['food'],available_meat={k:s[k] for k in MEAT_ITEMS})
        if action in ('dig_down','seal_above'):
            if action=='dig_down' and (shaft_reference is None or
                    math.hypot(s['x']-shaft_reference['x'],s['z']-shaft_reference['z'])>1.5):
                shaft_reference=dict(step=i,x=s['x'],y=s['y'],z=s['z'])
            def top(boundary):
                st=boundary['state'];grid=boundary.get('diagnostic',{}).get('priv',{}).get('grid')
                cell=[math.floor(st['x']),math.floor(st['y'])+2,math.floor(st['z'])]
                code=int(grid[grid_index(0,2,0)]) if grid is not None and len(grid)==9*21*21 else None
                return cell,code
            before_cell,before_code=top(pre);after_cell,after_code=top(post)
            spent=t['dirt']<s['dirt'] or t['cobblestone']<s['cobblestone']
            emit('dig_or_seal',y_before=s['y'],y_after=t['y'],dirt_delta=t['dirt']-s['dirt'],
                 cobblestone_delta=t['cobblestone']-s['cobblestone'],sealed_before=s['sealed'],sealed_after=t['sealed'],
                 sky_before=s['sky'],sky_after=t['sky'],duration=post['ticks']-pre['ticks'],
                 skill_id=a.get('skill_id'),phase_id=a.get('phase_id'),
                 shaft_reference=shaft_reference,
                 shaft_reference_basis='first dig_down pre-boundary in local horizontal attempt; derived, not private teacher anchor',
                 depth_before=None if shaft_reference is None else shaft_reference['y']-s['y'],
                 depth_after=None if shaft_reference is None else shaft_reference['y']-t['y'],
                 top_cell_before=before_cell,top_cell_after=after_cell,
                 top_code_before=before_code,top_code_after=after_code,
                 seal_confirmed=action=='seal_above' and spent and before_cell==after_cell and
                     before_code==1 and after_code not in (None,0,1,7,8))
    return events

def candidate_runs(actions):
    result=[]
    for i,a in enumerate(actions):
        if a['eligibility']=='candidate' and not a.get('setup'):
            if result and result[-1][1]==i:result[-1][1]=i+1
            else:result.append([i,i+1])
    return result

def hunt_attempts(m,events):
    attempts=[];active=None
    def close(stop,outcome):
        nonlocal active
        if active is None:return
        start=active['start'];segment=m['actions'][start:stop]
        phase={a.get('phase_id') for a in segment if a.get('skill_id')=='hunting'}
        facts=[e for e in events if start<=e['step']<stop]
        hits={e['species'] for e in facts if e['event']=='confirmed_hit'}
        pickups={e['species'] for e in facts if e['event']=='pickup'}
        active.update(stop=stop,replay_start=max(0,start-1),outcome=outcome,
            phases=sorted(phase),confirmed_hit_species=sorted(hits),pickup_species=sorted(pickups),
            complete_fact_chain={'find','track','approach','strike'}<=phase and bool(hits&pickups),
            student_whole_chain_eligible=all(a['eligibility']=='candidate' and not a.get('setup') for a in segment),
            independent_pickup_labels=sum(a.get('phase_id')=='pickup' for a in segment))
        attempts.append(active);active=None
    for i,a in enumerate(m['actions']):
        for e in a.get('controller_events',[]):
            if e['event']=='hunt_start':
                close(i,'restarted');s=m['trace'][i]['state']
                active=dict(start=i,trigger_tick=m['trace'][i]['ticks'],food=s['food'],meat=sum(s[k] for k in MEAT_ITEMS),
                    weapon=s['hand'],low_food_survive_day=m['task']=='survive_day' and s['food']<=15 and sum(s[k] for k in MEAT_ITEMS)==0,
                    tick_bin='before9000' if a['tick_before']<9000 else '9000_to_dusk' if a['tick_before']<SUNSET_TICK else 'dusk' if a['tick_before']<NIGHT_TICK else 'night')
            elif e['event'].startswith(('hunt_timeout','hunt_preempted','hunt_has_meat')):close(i,e['event'])
    close(len(m['actions']),m['recording_stop'])
    return attempts

def main():
    episodes=[];windows=[];events_all=[];hunts=[];diagnostic=[];annotations={};meal_chains=[];tick_bins=defaultdict(int)
    versions=read(H/'source_versions.json') if (H/'source_versions.json').exists() else {}
    teacher_versions={v['sha256']:v for v in versions.get('teachers',[])}
    for folder in sorted((OUT/'raw').glob('*')):
        if not (folder/'recording_manifest.json').exists():continue
        m=read(folder/'trace.json');n=len(m['actions']);source=rel(folder/'actions.npz')
        ep=dict(episode_id=folder.name,world_id=m['world_id'],seed=m['seed'],split=m['split'],task=m['task'],
                source=source if m['has_initial_boundary'] else None,replay=rel(folder/'trace.json'),
                has_initial_boundary=m['has_initial_boundary'],completed_actions=n,pending_dispatch=len(m['pending_dispatch']),
                stop=m['recording_stop'],error=m.get('error'),official_commit=m['official_commit'],source_hashes=m['source_hashes'])
        teacher_sha=m['source_hashes'].get((H/'controller.py').relative_to(ROOT).as_posix())
        ep.update(teacher_source_sha256=teacher_sha,teacher_commit=teacher_versions.get(teacher_sha,{}).get('commit'),
            recorder_commit=versions.get('recorder',{}).get('commit'))
        if m['has_initial_boundary']:
            ep.update(first_food=m['trace'][0]['state']['food'],last_food=m['trace'][-1]['state']['food'],
                      last_life=m['trace'][-1]['state']['life'],last_tick=m['trace'][-1]['ticks'],
                      source_sha256=digest(folder/'actions.npz'))
        episodes.append(ep)
        if not m['has_initial_boundary']:continue
        for a in m['actions']:
            for name,ticks in tick_exposure(a['tick_before'],a['tick_after']).items():tick_bins[name]+=ticks
        facts=factual_events(m)
        common=dict(episode_id=folder.name,source=source,replay=ep['replay'],seed=m['seed'],world_id=m['world_id'],split=m['split'],task=m['task'])
        events_all.extend(dict(common,**e) for e in facts)
        hunts.extend(dict(common,**h) for h in hunt_attempts(m,facts))
        ranges=candidate_runs(m['actions'])
        if ranges:
            with np.load(folder/'actions.npz',allow_pickle=False) as data:arrays={k:data[k] for k in data.files}
        for start,stop in ranges:
            target=OUT/'candidates'/(folder.name+'_%06d_%06d.npz'%(start,stop));target.parent.mkdir(exist_ok=True)
            sliced={k:v[start:stop] for k,v in arrays.items()}
            if target.exists():
                with np.load(target,allow_pickle=False) as existing:
                    if set(existing.files)!=set(sliced) or any(not np.array_equal(existing[k],v) for k,v in sliced.items()):
                        raise ValueError('candidate export changed; review before replacing')
            else:np.savez_compressed(target,**sliced)
            windows.append(dict(common,path=rel(target),sha256=digest(target),start=start,stop=stop,
                boundary_source=rel(folder/'boundaries.npz'),source_sha256=ep['source_sha256'],eligibility='candidate',
                status='preliminary_requires_agent3_admission',evidence_frames=[start,stop],setup=False))
        annotations[source]=m['actions']
        diagnostic.append(dict(common,start=0,stop=n,eligibility='mixed_diagnostic',teacher_only=sum(a['eligibility']=='teacher_only' for a in m['actions'])))
        equips={}
        for e in facts:
            if e['event']=='equip_meat':equips[e['meat']]=e['step']
            if e['event']=='actual_meal' and e['meat'] in equips:
                begin=equips[e['meat']];end=e['step']+1
                meal_chains.append(dict(common,meat=e['meat'],start=begin,stop=end,food_before=e['food_before'],food_after=e['food_after'],
                    student_eligible=all(a['eligibility']=='candidate' and not a.get('setup') for a in m['actions'][begin:end])))
    dump_rows(OUT/'episodes.jsonl',episodes);dump_rows(OUT/'windows.jsonl',windows)
    for side in ('train','validation'):
        # Only materialized, eligible rows enter these lists; raw mixed recordings stay diagnostic.
        (OUT/(side+'.txt')).write_text(''.join(p+'\n' for p in sorted({w['path'] for w in windows if w['split']==side})),encoding='utf8')
    dump_rows(H/'events.jsonl',events_all);dump_rows(H/'hunt_attempts.jsonl',hunts)
    dump_rows(H/'meal_chains.jsonl',meal_chains);dump_rows(H/'real_diagnostic_windows.jsonl',diagnostic)
    review_path=H/'manual_chain_reviews.jsonl'
    reviews=[json.loads(s) for s in review_path.read_text(encoding='utf8').splitlines() if s.strip()] if review_path.exists() else []
    accepted={(r['episode_id'],r['start'],r['stop']) for r in reviews if r.get('complete_chain_confirmed') is True}
    summary=dict(real_episodes=len(episodes),completed_actions=sum(e['completed_actions'] for e in episodes),candidate_windows=len(windows),
                 observed_game_ticks_by_bin=dict(tick_bins),game_tick_bin_edges=[0,9000,SUNSET_TICK,NIGHT_TICK],
                 actual_meals=sum(e['event']=='actual_meal' for e in events_all),equip_eat_chains=len(meal_chains),
                 low_food_hunt_attempts=sum(h['low_food_survive_day'] for h in hunts),
                 full_low_food_worlds={s:len({h['world_id'] for h in hunts if h['split']==s and h['low_food_survive_day'] and h['complete_fact_chain']}) for s in ('train','validation')},
                 full_low_food_worlds_basis='provisional_fact_chains_not_visual_acceptance',
                 reviewed_full_low_food_worlds={s:len({h['world_id'] for h in hunts if h['split']==s and h['low_food_survive_day'] and h['complete_fact_chain'] and (h['episode_id'],h['start'],h['stop']) in accepted}) for s in ('train','validation')})
    # Matrices count distinct worlds separately from events; absent coverage stays explicit.
    hunt_rows=[]
    for species,meat in SPECIES.items():
        for side in ('train','validation'):
            for scene in ('survive_day_food_le15_no_meat','other_legal_task'):
                hs=[x for x in hunts if x['split']==side and x['low_food_survive_day']==(scene=='survive_day_food_le15_no_meat')]
                fs=[e for e in events_all if e['split']==side and e.get('species')==species and any(
                    e['episode_id']==x['episode_id'] and x['start']<=e['step']<x['stop'] for x in hs)]
                good=[x for x in hs if x['complete_fact_chain'] and species in x['confirmed_hit_species'] and species in x['pickup_species']]
                reviewed=[x for x in good if (x['episode_id'],x['start'],x['stop']) in accepted]
                hunt_rows.append(dict(species=species,raw_meat=meat,split=side,scenario=scene,
                    hunt_attempts_all_species=len(hs),independent_worlds=len({e['world_id'] for e in fs}),
                    aim_confirmed=sum(e['event']=='aim' for e in fs),contact_attempts=sum(e['event']=='contact_attempt' for e in fs),
                    hit_confirmed=sum(e['event']=='confirmed_hit' for e in fs),pickup_confirmed=sum(e['event']=='pickup' for e in fs),
                    full_chains=len(good),full_chain_worlds=len({x['world_id'] for x in good}),
                    reviewed_full_chains=len(reviewed),reviewed_full_chain_worlds=len({x['world_id'] for x in reviewed}),
                    independent_pickup_labels=sum(e['event']=='independent_pickup_label' for e in fs),
                    independent_pickup_labels_in_full_chains=sum(x['independent_pickup_labels'] for x in good),
                    status='full_fields_are_provisional_facts_use_reviewed_fields_for_strict_world_target_student_admission_separate'))
    meal_rows=[]
    for meat in MEAT_ITEMS:
        for side in ('train','validation'):
            fs=[e for e in events_all if e['split']==side and e.get('meat')==meat]
            chains=[c for c in meal_chains if c['split']==side and c['meat']==meat]
            meal_rows.append(dict(meat=meat,split=side,equip_events=sum(e['event']=='equip_meat' for e in fs),
                actual_meals=sum(e['event']=='actual_meal' for e in fs),successful_chains=len(chains),
                independent_worlds=len({c['world_id'] for c in chains}),candidate_chains=sum(c['student_eligible'] for c in chains),
                full_food_controls=sum(e['event']=='full_food_control' for e in fs),status='confirmed_by_hand_species_food_deltas'))
    for path,rows in ((H/'hunt_coverage.csv',hunt_rows),(H/'meal_coverage.csv',meal_rows)):
        with path.open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(H/'live_summary.json',summary);print(json.dumps(summary))
if __name__=='__main__':main()
