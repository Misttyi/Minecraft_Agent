"""Separate evidence events, continuous chains, original attempts, and release gates."""
import csv
from collections import defaultdict
from evidence.agent2.phase0.common import *

def main():
    trajectories=rows(OUT/'trajectories.jsonl');windows=rows(OUT/'windows.jsonl');annotations=rows(OUT/'annotations.jsonl')
    tr={t['trajectory_id']:t for t in trajectories}
    groups=defaultdict(list)
    for a in annotations: groups[a['path']].append(a)
    events=[]; chains=[]
    for w in windows:
        aa=groups[w['path']]; t=tr[w['trajectory_id']]
        common=dict(trajectory_id=t['trajectory_id'],world_id=t['world_id'],seed=t['seed'],split=t['split'],window_path=w['path'],replay_path=t['replay_path'])
        for a in aa:
            for ev in a['evidence']:
                if ev.startswith('event:'):
                    events.append(dict(**common,event=ev[6:],step=a['step'],tick_before=a['tick_before'],tick_after=a['tick_after']))
        ee=[e for e in events if e['window_path']==w['path']]
        def first(event,after=-1):
            return next((e['step'] for e in ee if e['event']==event and e['step']>after),None)
        hitrow=first('prey_hit'); pickup=first('meat_pickup',-1 if hitrow is None else hitrow-1)
        if hitrow is not None and pickup is not None:
            chains.append(dict(**common,chain='confirmed_hit_to_pickup',start=hitrow,stop=pickup+1,status='event_chain_not_full_find_track_audit'))
            # Check every hit in order, as some animals are struck at first sight
            # before a subsequent chase and independently verified further strikes.
            for strike in (e['step'] for e in ee if e['event']=='prey_hit'):
                findrow=next((a['step'] for a in aa if a['skill_id']=='hunting' and a['phase_id']=='find' and a['step']<strike),None)
                trackrow=next((a['step'] for a in aa if a['skill_id']=='hunting' and a['phase_id'] in ('track','approach') and findrow is not None and findrow<a['step']<strike),None)
                meat=first('meat_pickup',strike-1)
                if trackrow is not None and meat is not None:
                    chains.append(dict(**common,chain='hunting_find_track_strike_pickup',start=findrow,stop=meat+1,track=trackrow,hit=strike,
                        earlier_confirmed_strike=hitrow if hitrow<strike else None,status='ordered_intent_and_state_verified_visual_review_required'))
                    break
        meal=first('actual_meal')
        if meal is not None:
            trace,_,_=replay(ROOT/t['replay_path'])
            full=next((i for i in range(w['start'],meal+1) if trace[i]['food']==20 and trace[i]['meat']>0 and trace[i]['hand'] in ('beef','porkchop','cooked_beef','cooked_porkchop')),None)
            edible=next((i for i in range(full or meal,meal+1) if trace[i]['food']<20 and trace[i]['meat']>0),None)
            meat=first('meat_pickup')
            if full is not None and edible is not None and meat is not None and meat<full:
                chains.append(dict(**common,chain='meat_source_full_to_actual_meal',start=meat,stop=meal+1,full=full,edible=edible,status='state_verified'))
        land=first('left_water'); resource=first('resource_pickup',-1 if land is None else land)
        if land is not None and resource is not None:
            chains.append(dict(**common,chain='leave_water_then_resource',start=w['start'],stop=resource+1,status='state_verified'))
        seal=first('actual_seal')
        if seal is not None: chains.append(dict(**common,chain='actual_seal',start=max(w['start'],seal-3),stop=seal+1,status='state_verified'))
        material=first('crafted_planks'); table=first('crafted_crafting_table'); placed=first('table_inventory_decrease')
        if material is not None and table is not None and placed is not None and material<table<placed:
            chains.append(dict(**common,chain='materials_make_place_table',start=material,stop=placed+1,status='inventory_verified_visual_check_required'))
    # An actually reacquired prey can start a separate track/approach-to-pickup
    # lesson. Never manufacture a find label or join across excluded setup.
    for c in rows(HERE/'recovery_events.jsonl'):
        if c['chain'] not in ('active_reacquire_same_prey','post_setup_reacquire_same_prey'): continue
        w=next(w for w in windows if w['path']==c['path'])
        x=tr[w['trajectory_id']]; t,_,_=replay(ROOT/x['replay_path'])
        track=next((a['step'] for a in groups[w['path']] if a['step']>=c['stop'] and a['skill_id']=='hunting'
                    and a['phase_id'] in ('track','approach')),None)
        if track is None:continue
        h=next((j for j in range(track+1,w['stop']) if hit(t[j],t[j+1])
                and any(e.get('id')==c['entity'] and any(f.get('id')==c['entity'] and f['life']<e['life']
                        for f in t[j+1].get('targets',[])) for e in t[j].get('targets',[]))),None)
        if h is None:continue
        pick=next((j for j in range(h,w['stop']) if gained(t[j],t[j+1],'meat')),None)
        if pick is not None:
            chains.append(dict(chain='reacquire_same_prey_track_hit_pickup',trajectory_id=x['trajectory_id'],world_id=x['world_id'],
                         seed=x['seed'],split=x['split'],window_path=w['path'],replay_path=x['replay_path'],
                         start=c['start'],stop=pick+1,reacquired=c['stop'],tracked=track,hit=h,entity=c['entity'],
                         status='reacquisition_not_initial_find'))
    # Include only chains wholly contained in a selected window; full raw bouts
    # remain in live_events.jsonl even when labels are excluded.
    for fn in ('live_events.jsonl','recovery_events.jsonl','shore_cases.jsonl'):
        seen=set((r['chain'],r['trajectory_id'],r['start'],r['stop']) for r in chains)
        for c in rows(HERE/fn):
            if c.get('success') is False or c.get('eligible') is False: continue
            name={'recovery_unstick_to_resource':'recovery_unstick'}.get(c['chain'],c['chain'])
            rp=c.get('replay',c.get('replay_path',c.get('source')))
            for w in windows:
                x=tr[w['trajectory_id']]
                if x['replay_path']!=rp or not (w['start']<=c['start']<c['stop']<=w['stop']): continue
                key=(name,w['trajectory_id'],c['start'],c['stop'])
                if key not in seen:
                    seen.add(key)
                    chains.append(dict(chain=name,trajectory_id=w['trajectory_id'],world_id=x['world_id'],seed=x['seed'],
                                       split=x['split'],window_path=w['path'],replay_path=rp,start=c['start'],stop=c['stop'],
                                       status='state_verified',detail_index=fn))
    # One blocked-motion onset may satisfy both downstream endpoints; count it once in the union.
    unstick={}
    for c in chains:
        if c['chain'] in ('recovery_unstick','recovery_unstick_sustained_motion'):
            key=(c['trajectory_id'],c['start'])
            if key not in unstick or c['stop']<unstick[key]['stop']: unstick[key]=c
    chains.extend(dict(c,chain='recovery_unstick_verified',endpoint=c['chain']) for c in unstick.values())
    write(HERE/'events.jsonl',events);write(HERE/'chains.jsonl',chains)
    with (HERE/'chain_coverage.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['chain','split','continuous_windows','independent_worlds','seeds','status']);writer.writeheader()
        for name in ('confirmed_hit_to_pickup','meat_source_full_to_actual_meal','leave_water_then_resource','actual_seal','materials_make_place_table','combat_retreat','combat_confirmed_hit','recovery_unstick','hunting_find_track_strike_pickup','land_enter_water_exit_to_resource','active_reacquire_same_prey','post_setup_reacquire_same_prey','shore_detour_to_log','underwater_air_restored','post_setup_water_exit_to_log','recovery_unstick_sustained_motion','recovery_unstick_verified','reacquire_same_prey_track_hit_pickup'):
            for split in ('train','validation'):
                cc=[c for c in chains if c['chain']==name and c['split']==split]
                seeds=sorted({c['seed'] for c in cc})
                writer.writerow(dict(chain=name,split=split,continuous_windows=len(cc),independent_worlds=len(seeds),seeds=' '.join(map(str,seeds)),status='candidate_evidence' if cc else 'not_confirmed'))
    # Denominators from the full recovery source, including failures and unused worlds.
    attempts=[]
    for e in rows(REC/'evidence/agent2/recovery_v4/episodes.jsonl'):
        attempts.append(dict(source_commit='e9efdf0',seed=e['seed'],task=e['task'],split=e['world_split'],original_decisions=e['decisions'],original_success=e['success'],stages=e['stage_observation_indices'],reused=any(t['seed']==e['seed'] and t['task']==e['task'] and t['provenance_commit']=='e9efdf0' for t in trajectories)))
    write(HERE/'historical_attempts.jsonl',attempts)
    # Report selected-row stage runs separately from whole-game success rates.
    phase_stats=defaultdict(lambda:dict(attempts=0,actions=0,successes=0,failures=0,unknown=0,worlds=set()))
    for w in windows:
        aa=groups[w['path']];trajectory=tr[w['trajectory_id']];chunks=[]
        for a in aa:
            key=(a['skill_id'],a['phase_id'])
            if not chunks or chunks[-1][0]!=key: chunks.append((key,[]))
            chunks[-1][1].append(a)
        for (skill,phase),chunk in chunks:
            d=phase_stats[(trajectory['split'],skill,phase)]
            d['attempts']+=1;d['actions']+=len(chunk);d['worlds'].add(trajectory['world_id'])
            yes=any(a['success'] is True for a in chunk);no=any(a['failure'] is True for a in chunk)
            d['successes']+=int(yes);d['failures']+=int(no);d['unknown']+=int(not yes and not no)
    with (HERE/'stage_attempts.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['split','skill_id','phase_id','attempts','actions','successes','failures','unknown','worlds','denominator']);writer.writeheader()
        for (split,skill,phase),d in sorted(phase_stats.items()):
            writer.writerow(dict(split=split,skill_id=skill,phase_id=phase,**{k:v for k,v in d.items() if k!='worlds'},worlds=len(d['worlds']),denominator='maximal_same_phase_run_within_selected_window;not_all_original_attempts'))
    # A small real cross-skill read-in sample. The indices refer to the main package.
    sample=next(w for w in windows if tr[w['trajectory_id']]['source_path']=='runs/demo/route3_fresh/craft_3102.npz' and w['start']==0 and w['stop']==31)
    write(HERE/'sample_window.json',[dict(window=sample,trajectory=tr[sample['trajectory_id']],annotations=groups[sample['path']],signoff='pending_agent3')])
    print('events',len(events),'chains',len(chains),'historical_attempts',len(attempts))

if __name__=='__main__': main()
