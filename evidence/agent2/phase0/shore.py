"""Recover auditable dry-bank manoeuvres and diagnostic water-entry context from the old lessons."""
from evidence.agent2.phase0.common import *
from evidence.agent2.phase0.recovery_events import dist, MOVE

def main():
    windows=rows(OUT/'windows.jsonl')
    src={r['source_path']:r for r in rows(OUT/'trajectories.jsonl')}
    cases=[]
    for ep in rows(ROOT/'evidence/agent2/dagger01/episodes.jsonl'):
        x=src.get(ep['source'])
        if not x: continue
        case=ep['cases'].get('avoid_to_log',{})
        if not case.get('success'): continue
        lo,moved,stop=case['detail']['window']
        w=next((w for w in windows if w['trajectory_id']==x['trajectory_id'] and w['start']<=lo and stop<=w['stop']),None)
        if not w: continue
        t,_,_=replay(ROOT/x['replay_path'])
        assert ep['sha256']==x['source_sha256']
        assert t[lo]['water_distance'] is not None and t[lo]['water_distance']<=6
        assert dry(t[lo]) and all(r['foot']!=7 and r['ground']!=7 for r in t[lo:stop+1])
        turns=[j for j in range(lo+1,moved+1) if t[j]['macro'].startswith('turn')]
        assert turns and dist(t[lo],t[moved])>=2 and any(gained(t[j-1],t[j],'log') for j in range(moved,stop+1))
        cases.append(dict(chain='shore_detour_to_log',seed=x['seed'],split=x['split'],path=w['path'],source=x['replay_path'],
                          start=lo,stop=stop,turns=turns,moved=moved,
                          evidence='historical reviewed lesson; nearby water, turn, actual dry route and log gain'))
    for x in src.values():
        if not x['setup_ranges'] or x.get('provenance_commit')=='phase0_live': continue
        t,_,_=replay(ROOT/x['replay_path'])
        lo=x['setup_ranges'][-1][1]
        if t[lo].get('foot')!=7: continue
        enter=next((j for j in range(lo,0,-1) if t[j].get('foot')==7 and t[j-1].get('foot')!=7),None)
        bank=None if enter is None else next((j for j in range(enter-1,-1,-1) if dry(t[j])),None)
        if bank is None: continue
        for w in windows:
            if w['trajectory_id']!=x['trajectory_id'] or w['start']!=lo: continue
            land=next((j for j in range(lo+1,w['stop']) if dry(t[j]) and dry(t[j+1])),None)
            if land is None:continue
            end=next((j for j in range(land+1,w['stop']+1) if gained(t[j-1],t[j],'log')),None)
            if end is not None and all(t[j].get('foot')!=7 for j in range(land,end+1)):
                cases.append(dict(chain='post_setup_water_exit_to_log',seed=x['seed'],split=x['split'],path=w['path'],
                    source=x['replay_path'],start=lo,stop=end,context_bank=bank,context_entry=enter,landed=land,
                    evidence='Dry bank and actual entry are source context. Selected teacher actions start in water.'))
    write(HERE/'shore_cases.jsonl',cases)
    print([(r['split'],r['seed']) for r in cases])

if __name__=='__main__':main()
