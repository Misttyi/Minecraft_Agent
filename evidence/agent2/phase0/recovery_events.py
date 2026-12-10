"""Window-local recovery and active prey reacquisition, using real observation boundaries."""
import csv
import math
from collections import defaultdict
from evidence.agent2.phase0.common import HERE, OUT, ROOT, dry, gained, replay, rows, write

MOVE = {'forward','forward_jump','sprint_jump'}
ADJUST = {'turn_left','turn_right','turn_left_big','turn_right_big','back','forward_jump'}
RESOURCE = ('log','coal','cobblestone','meat')
NAMES = ('recovery_unstick_to_resource','land_enter_water_exit_to_resource','active_reacquire_same_prey','post_setup_reacquire_same_prey','recovery_unstick_sustained_motion')


def dist(a,b):
    return math.hypot(a['x']-b['x'],a['z']-b['z'])


def detect(t,lo,hi):
    found = []
    last = defaultdict(lambda:-1)
    def record(name,i,j,**details):
        if i<last[name]: return
        last[name] = j
        found.append(dict(chain=name,start=i,stop=j,**details))
    def resource(a,b):
        return next((j for j in range(a,b+1) if any(gained(t[j-1],t[j],k) for k in RESOURCE)),None)
    for i in range(lo,hi):
        if dry(t[i]) and t[i+1].get('foot')==7:
            leave=next((j for j in range(i+2,hi) if dry(t[j]) and dry(t[j+1])),None)
            if leave is not None:
                end=resource(leave+1,min(hi,leave+64))
                if end is not None and all(t[j].get('foot')!=7 for j in range(leave,end+1)):
                    record(NAMES[1],i,end,entered=i+1,dry=leave)
        if i+5<=hi and all(t[j]['macro'] in MOVE and dist(t[i],t[j])<.3 and abs(t[j]['y']-t[i]['y'])<.6
                            for j in range(i+1,i+4)):
            j=i+4
            if t[j]['macro'] not in ADJUST or t[j]['macro']==t[j-1]['macro']: continue
            moved=next((k for k in range(j,min(j+8,hi)+1) if t[k]['macro'] in MOVE and dist(t[i],t[k])>=1.5),None)
            if moved is None: continue
            # Independent locomotion endpoint: actually travel in the recovered heading
            # on subsequent forward commands. Resource gain is a separate stronger endpoint.
            vx=t[moved]['x']-t[i]['x']; vz=t[moved]['z']-t[i]['z']
            d=math.hypot(vx,vz)
            resume=next((k for k in range(moved+1,min(hi,moved+8)+1)
                        if t[k]['macro'] in MOVE and sum(t[j]['macro'] in MOVE for j in range(moved+1,k+1))>=2
                        and ((t[k]['x']-t[moved]['x'])*vx+(t[k]['z']-t[moved]['z'])*vz)/d>=2.5
                        and all(r['life']>=t[i]['life'] and r.get('air',300)>=290 for r in t[i:k+1])),None)
            if resume is not None: record(NAMES[4],i,resume,adjusted=j,moved=moved)
            end=resource(moved,min(hi,moved+32))
            if end is not None and all(r['life']>=t[i]['life'] and r.get('air',300)>=290 for r in t[i:end+1]):
                record(NAMES[0],i,end,adjusted=j,moved=moved)
    active={}
    for j in range(lo,hi+1):
        vis={e['id'] for e in t[j].get('targets',[]) if e.get('id') and e['name'] in ('Cow','Pig')}
        for uid in vis:
            if uid in active:
                seen,action=active[uid]
                if seen+1<j and action is not None:
                    record(NAMES[2],seen,j,return_action=action,entity=uid)
            active[uid]=(j,None)
        uid=t[j].get('missing_id')
        if uid in active and uid not in vis and t[j].get('search_phase') in ('return_to_sighting','sweep_last_sighting') and t[j]['macro'] in MOVE|ADJUST:
            active[uid]=(active[uid][0],j)
    # The v4 corrective lessons intentionally lost the target in excluded setup.
    # Record that provenance separately. No setup action appears in the BC interval.
    if lo < hi and t[lo].get('lesson_stage')=='setup_departure':
        uid=t[lo+1].get('missing_id')
        def visible(j):
            return bool(uid) and any(e.get('id')==uid and e.get('life',0)>0 for e in t[j].get('targets',[]))
        seen=next((j for j in range(lo-1,-1,-1) if visible(j)),None)
        regain=next((j for j in range(lo+1,hi+1) if visible(j)),None)
        active=next((j for j in range(lo+1,(regain or lo)+1)
                     if t[j].get('missing_id')==uid and t[j].get('search_phase') in ('return_to_sighting','sweep_last_sighting')
                     and t[j]['macro'] in MOVE|ADJUST),None)
        if seen is not None and not visible(lo) and regain is not None and active is not None:
            record(NAMES[3],lo,regain,entity=uid,context_last_seen=seen,return_action=active-1,
                   context_note='Pre-window sighting for identity only; setup actions excluded.')
    return found


def main():
    tr={r['trajectory_id']:r for r in rows(OUT/'trajectories.jsonl')}
    records=[]
    for w in rows(OUT/'windows.jsonl'):
        src=tr[w['trajectory_id']]
        trace,_,_=replay(ROOT/src['replay_path'])
        for c in detect(trace,w['start'],w['stop']):
            records.append(dict(**c,seed=src['seed'],split=w['split'],path=w['path'],replay_path=src['replay_path'],
                                tick_before=trace[c['start']]['ticks'],tick_after=trace[c['stop']]['ticks']))
    write(HERE/'recovery_events.jsonl',records)
    with (HERE/'recovery_coverage.csv').open('w',newline='',encoding='utf8') as f:
        out=csv.writer(f);out.writerow(['chain','split','chains','worlds','seeds'])
        for name in NAMES:
            for split in ('train','validation'):
                sub=[r for r in records if r['chain']==name and r['split']==split]
                seeds=sorted({r['seed'] for r in sub})
                out.writerow([name,split,len(sub),len(seeds),' '.join(map(str,seeds))])
    print((HERE/'recovery_coverage.csv').read_text())

if __name__=='__main__':
    main()
