"""Detect recoveries in full new recordings. All success intervals use [start, stop) actions."""
import csv
import math
from collections import defaultdict
from evidence.agent2.phase0.common import HERE, OUT, ROOT, arrays, rel, replay, rows, sha, write
from evidence.agent2.phase0.recovery_events import detect, dist
from mc_rl.macros import MACROS

LIVE = OUT/'raw/live'


def entity(r,uid):
    return next((e for e in r.get('hostile_entities',[]) if e['id']==uid),None)


def hd(r,e):
    return math.hypot(r['x']-e['x'],r['z']-e['z'])


def close_contact(r,e):
    return e is not None and hd(r,e)<=4 and abs(r['y']-e['y'])<=3


def hit(a,b):
    ray=a.get('ray') or ''
    if b['macro']!='attack' or not ray.startswith('entity:'):
        return None
    typ,depth=ray[7:].split('@')
    if float(depth)>3.2 or typ not in ('Zombie','Skeleton','Spider','Creeper'): return None
    matching=[e for e in a.get('hostile_entities',[]) if e['name']==typ and close_contact(a,e)]
    if len(matching)!=1: return None
    before=matching[0]
    after=entity(b,before['id'])
    if after and after['life']<before['life']:
        return before['id']
    return None


def contacts(t):
    attempts=[]
    i=0
    while i<len(t)-1:
        a,b=t[i:i+2]
        if b['macro']=='attack' and a.get('nearest_hostile') is not None:
            uid=hit(a,b)
            lo=i
            if uid:
                while (lo>0 and i-lo<8 and t[lo].get('corrective_intent')=='engage'
                       and close_contact(t[lo-1],entity(t[lo-1],uid))):
                    lo-=1
            attempts.append(dict(chain='combat_confirmed_hit',start=lo,hit_action=i,stop=i+1,entity=uid,success=bool(uid)))
        if b.get('corrective_intent')!='retreat':
            i+=1;continue
        uid=b['threat_id']
        j=i+1
        while j<len(t) and t[j].get('corrective_intent')=='retreat' and t[j]['threat_id']==uid:
            j+=1
        # Keep the contact, witnessed separation of the same entity, and three subsequent
        # safe boundaries inside one intentional bout. Disappearance alone is insufficient.
        far=None
        for k in range(i+1,j-3):
            e=entity(t[k],uid)
            if e and hd(t[k],e)>=7 and dist(t[i],t[k])>=3 and all(
                r.get('nearest_hostile') is not None and r['nearest_hostile']>=6
                and r['life']>=t[k]['life'] and r['life']>0 for r in t[k:k+4]):
                far=k;break
        ok=close_contact(a,entity(a,uid)) and far is not None
        attempts.append(dict(chain='combat_retreat',start=i,stop=far+3 if ok else j-1,
                             entity=uid,separation=far,success=ok))
        i=j-1
    return attempts


def inspect(p):
    from evidence.agent2.phase0.verify import array_check, check
    import numpy as np
    task,seed=p.stem.rsplit('_',1)
    seed=int(seed)
    rp=LIVE/'replays'/p.name
    d=arrays(p);t,frames,m=replay(rp)
    n=len(d['labels'])
    check(m['seed']==seed and m['episode']['task']==task,'recording identity')
    array_check(d,task)
    check(m['episode']['teacher_sha256']==sha(ROOT/'mc_rl/expert.py'),'teacher revision')
    revision='collect.py' if seed==61240 else 'collect_v2.py'
    check(m['episode']['collector_sha256']==sha(HERE/revision),'corrector revision')
    check(t[0]['macro']=='reset' and len(t)==len(frames)==n+1 and np.array_equal(d['pov'],frames[:-1]),'new source boundary')
    check([MACROS[x] for x in d['labels']]==[r['macro'] for r in t[1:]],'new source action alignment')
    check(all(a['ticks']<b['ticks'] for a,b in zip(t,t[1:])),'new source clock')
    plans=[j for j in rows(OUT/'collection_plan.jsonl') if j['seed']==seed and j['source']=='phase0_live']
    if len(plans)!=1 or plans[0]['task']!=task: raise ValueError('allocation mismatch')
    common=dict(seed=seed,task=task,split=plans[0]['split'],source=rel(p),replay=rel(rp),
                source_sha256=sha(p),replay_sha256=sha(rp))
    attempts=contacts(t)
    # Respiratory recovery is independently useful. Keep only the actual swim
    # commands from an underwater low-air observation, even when no landing follows.
    for i in range(n):
        if task not in ('hunt','eat','survive_day','nightfall','shelter') or t[i]['air']>=300 or t[i].get('foot')!=7 or (i and t[i-1]['air']<300): continue
        end=next((j for j in range(i+1,min(n,i+24)+1) if t[j]['air']==300),None)
        ok=end is not None and all(t[j]['life']>=t[i]['life'] for j in range(i,end+1)) and all(
            t[j]['macro'] in ('forward_jump','sprint_jump','look_up','look_level','turn_left','turn_right','turn_right_big','turn_left_big')
            for j in range(i+1,end+1))
        attempts.append(dict(chain='underwater_air_restored',start=i,stop=end if end is not None else min(n,i+24),success=ok))
    for c in detect(t,0,n):
        if task=='combat' and c['chain'].startswith('recovery_unstick'): continue
        attempts.append(dict(**c,success=True))
    if any(r.get('hunt_controller_sha256') for r in t):
        from evidence.agent2.phase0.common import hit as prey_hit,gained
        from evidence.agent2.phase0.build import label
        check(all(r.get('hunt_controller_sha256')==sha(HERE/'hunt_collect.py') for r in t),'hunt controller revision')
        f=next((j for j in range(n) if t[j+1].get('hunt_pre_intent')=='find'),None)
        track=None if f is None else next((j for j in range(f+1,n) if t[j+1].get('target_sector_acquired')
                    and (label(t,j,task) or {}).get('skill_id')=='hunting'
                    and (label(t,j,task) or {}).get('phase_id') in ('track','approach')),None)
        h=None if track is None else next((j for j in range(track+1,n) if prey_hit(t[j],t[j+1])),None)
        end=None if h is None else next((j+1 for j in range(h,n) if gained(t[j],t[j+1],'meat')),None)
        ok=end is not None and all(label(t,j,task) is not None for j in range(f,end))
        attempts.append(dict(chain='new_hunt_from_initial_search',start=f if f is not None else 0,stop=end or n,
                         tracked=track,hit_action=h,success=ok))
    setup={j-1 for j,r in enumerate(t) if j and r.get('lesson_stage')=='setup_departure'}
    if any(r.get('shore_controller_sha256') for r in t):
        check(all(r.get('shore_controller_sha256')==sha(HERE/'shore_collect.py') for r in t),'shore controller revision')
    if any(r.get('bank_controller_sha256') for r in t):
        check(all(r.get('bank_controller_sha256')==sha(HERE/'bank_collect.py') for r in t),'bank controller revision')
        from evidence.agent2.phase0.common import dry,gained
        j=0
        while j<n:
            if not t[j+1].get('bank_avoid_action'): j+=1;continue
            lo=j
            while j<n and t[j+1].get('bank_avoid_action'): j+=1
            moved=next((k for k in range(lo+1,j+1) if dist(t[lo],t[k])>=2),None)
            end=next((k for k in range(j+1,min(n,j+90)+1) if gained(t[k-1],t[k],'log')),None)
            ok=(dry(t[lo]) and t[lo+1]['water_ahead_before_action'] and moved is not None and end is not None
                and any(t[k]['macro'].startswith('turn') for k in range(lo+1,j+1))
                and all(r['foot']!=7 and r['ground']!=7 and r['life']>=t[lo]['life'] for r in t[lo:end+1]))
            attempts.append(dict(chain='shore_detour_to_log',start=lo,stop=end if ok else j,moved=moved,success=bool(ok)))
    for a in attempts:
        a['eligible']=not any(j in setup for j in range(a['start'],a['stop']))
    # Preserve a source-context demonstration separately when entry was legal setup.
    # Admit only the uninterrupted teacher response after the final setup action.
    if setup:
        from evidence.agent2.phase0.common import dry,gained
        lo=max(setup)+1
        enter=next((j for j in range(1,lo+1) if t[j].get('foot')==7 and t[j-1].get('foot')!=7),None)
        bank=next((j for j in range((enter or 0)-1,-1,-1) if dry(t[j])),None)
        if lo<n and t[lo].get('foot')==7 and bank is not None:
            land=next((j for j in range(lo+1,n) if dry(t[j]) and dry(t[j+1])),None)
            end=None if land is None else next((j for j in range(land+1,n+1) if gained(t[j-1],t[j],'log')),None)
            ok=end is not None and not any(t[j].get('foot')==7 for j in range(land,end+1))
            attempts.append(dict(chain='post_setup_water_exit_to_log',start=lo,stop=end if ok else n,
                            context_bank=bank,context_entry=enter,landed=land,success=ok,eligible=True))
    return [dict(**common,**a) for a in attempts], dict(**common,decisions=n,ticks=t[-1]['ticks'],
      contact_boundaries=sum(any(close_contact(r,e) for e in r.get('hostile_entities',[])) for r in t),
      foot_water_boundaries=sum(r.get('foot')==7 for r in t),
      observed_water_entries=sum(b.get('foot')==7 and a.get('foot')!=7 for a,b in zip(t,t[1:])),
      setup_actions=len(setup),recording_stop=m['episode']['recording_stop'])


def discover():
    events=[]; episodes=[]
    for p in sorted(LIVE.glob('*.npz')):
        found,ep=inspect(p)
        episodes.append(ep);events.extend(found)
    return events,episodes


def main():
    events,episodes=discover()
    write(HERE/'live_events.jsonl',events);write(HERE/'live_recordings.jsonl',episodes)
    for ep in episodes:
        print(ep['seed'], ep['decisions'], ep['ticks'],ep['contact_boundaries'],
          [(e['chain'],e['start'],e['stop']) for e in events if e['seed']==ep['seed'] and e['success']])

if __name__=='__main__': main()
