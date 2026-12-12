"""Census existing Phase0 evidence and inspect the archived night failure only."""
import json, math, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from .audit_history import H,D,read,write,contact

ROOT=H.parents[2]
def run():
    out=ROOT/'runs/demo/phase0_v2_supplement';census=[];examples=[];all_retreat=[]
    for raw in sorted((out/'raw').iterdir()):
        if not (raw/'trace.json').exists():continue
        tr=json.loads((raw/'trace.json').read_text(encoding='utf8'));acts=tr['actions'];states=tr['trace']
        candidates=[];retreat=[];gains=[]
        for i,a in enumerate(acts):
            b,c=states[i],states[i+1];s,u=b['state'],c['state'];ray=b.get('diagnostic',{}).get('priv',{}).get('ray') or {}
            delta=u['log']-s['log']
            if delta>0:
                gains.append(dict(step=i,action=a['macro'],delta=delta,ray=ray))
                if a['macro']=='chop' and ray.get('type')=='log' and a.get('skill_id')=='gathering':candidates.append(i)
            if a.get('skill_id')=='combat' and a.get('phase_id')=='retreat':
                r=dict(episode=raw.name,split=tr['split'],step=i,tick=b['ticks'],action=a['macro'],
                    eligibility=a['eligibility'],basis=a['basis'],
                    displacement=math.hypot(u['x']-s['x'],u['z']-s['z']),
                    life_before=s['life'],life_after=u['life'],air_before=s['air'],air_after=u['air'],
                    nearest_hostile_before=b.get('nearest_hostile'),nearest_hostile_after=c.get('nearest_hostile'))
                retreat.append(r)
        if candidates:
            i=candidates[0];examples.append(dict(episode=raw.name,split=tr['split'],step=i,
                tick=states[i]['ticks'],action=acts[i],before=states[i]['state'],after=states[i+1]['state'],
                before_file=f'{raw.relative_to(ROOT).as_posix()}/boundaries/{i:06}.json',
                before_sha256=hashlib.sha256((raw/'boundaries'/f'{i:06}.json').read_bytes()).hexdigest()))
        all_retreat+=retreat
        census.append(dict(episode=raw.name,seed=tr['seed'],split=tr['split'],actions=len(acts),
            trace_sha256=hashlib.sha256((raw/'trace.json').read_bytes()).hexdigest(),
            skills=dict(Counter(a['skill_id']+'/'+a['phase_id'] for a in acts)),
            eligibility=dict(Counter(a['eligibility'] for a in acts)),log_gains=gains,
            ray_log_chop_gain_steps=candidates,combat_retreat_rows=len(retreat)))
    write(H/'phase0_census.json',census);write(H/'phase0_harvest_candidates.json',examples);write(H/'phase0_retreat_rows.json',all_retreat)
    # Representative successful harvest pre/post pairs; inventory is independent evidence.
    chosen=examples[:6];items=[]
    for x in chosen:
        raw=out/'raw'/x['episode'];a=np.load(raw/'boundaries.npz',allow_pickle=False)
        for i in [x['step'],x['step']+1]:items.append((a['pov'][i],[x['episode']+' '+x['split'],f'boundary {i} / action {x["step"]}',f'log {x["before"]["log"]} -> {x["after"]["log"]}']))
    contact(items,H/'visual_review/phase0_harvest.png',columns=4)
    night=H/'inputs/e13a777/runs/bc/phase1_2_joint_eval/eval/minerl'
    obs=read(night/'seed_91031611.observations.jsonl.gz');mac=read(night/'seed_91031611.macros.jsonl.gz');pov=np.load(night/'seed_91031611.pov.npz')
    assert len(obs)==len(pov['pov'])==len(mac)+1
    assert all(o['tick']==int(t) for o,t in zip(obs,pov['ticks']))
    retreat=[(i,r) for i,r in enumerate(mac) if r.get('actual_condition')=='combat/retreat']
    rows=[]
    for i,r in retreat:
        b,c=r['state'],r['state_after']
        rows.append(dict(index=i,tick=r['tick'],tick_after=r['tick_after'],action=r['action'],
             source=r['source'],pos=b['pos'],pos_after=c['pos'],life=b['life'],life_after=c['life'],
             air=b['air'],air_after=c['air'],displacement=math.dist(b['pos'][::2],c['pos'][::2])))
    selected=sorted(set([i for i,r in retreat]+[len(obs)-1]))
    for start in range(0,len(selected),9):
        items=[]
        for i in selected[start:start+9]:
            r=obs[i];life=r['raw']['life_stats'];action=mac[i]['action'] if i<len(mac) else 'terminal'
            items.append((pov['pov'][i],[f'91031611 boundary={i} tick={r["tick"]}',action,f'life={life["life"]} air={life["air"]}']))
        contact(items,H/f'visual_review/night_retreat_{start//9}.png')
    write(H/'night_failure.json',dict(seed=91031611,observations=len(obs),macros=len(mac),
        retained_frames=selected,retreat=rows,final=obs[-1],real_starts=0,
        limitation='Original CBC1.1+M1.2 execution; no expert execution in this world.'))
    print(json.dumps(dict(worlds=len(census),macros=sum(x['actions'] for x in census),harvest_worlds=len(examples),
          retreat_rows=len(all_retreat),night_retreat_rows=len(rows),night_selected=len(selected))))
if __name__=='__main__':run()
